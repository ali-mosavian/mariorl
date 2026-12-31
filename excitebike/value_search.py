"""Policy-guided MCTS with FCEUmm transitions and a learned continuation value."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from dataclasses import field
from functools import lru_cache
from pathlib import Path

import mario_single_env as native
import numpy as np
import torch

from .branches import Outcome
from .game import CLEAN_BONUS
from .game import LIMIT
from .game import PERIOD
from .game import STEERING
from .game import Action
from .game import Game
from .game import finish_reward
from .learn import Prediction
from .policy import Policy
from .policy import load
from .search import HORIZON
from .search import SIMULATIONS
from .search import speed
from .search import throttle
from .targets import race_context
from .transitions import Transitions

DEPTH = 3
WIDTH = len(STEERING)
VALUE_SCALE = 36.0
EXPLORE = 0.045
TRACE = np.dtype(
    [("inputs", "u1", (DEPTH, 2)), ("score", "<f4"), ("value", "<f4"), ("utility", "<f4"), ("clean_first", "?")]
)


class Continuation(torch.nn.Module):
    def __init__(self, policy: Policy, prediction: Prediction) -> None:
        super().__init__()
        self.policy = policy
        self.value = prediction.value

    def forward(self, x: torch.Tensor, road: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        features = self.policy.features(x, road)
        horizon = torch.full((context.shape[0], 1), DEPTH / HORIZON)
        inputs = torch.cat((features, context, horizon), dim=1)
        return self.value(inputs).flatten().clamp(-1, 1 + CLEAN_BONUS)


@dataclass(frozen=True, slots=True)
class Actor:
    policy: Policy
    prediction: Prediction
    continuation: torch.nn.Module
    cache: dict[tuple[bytes, ...], float] = field(default_factory=dict, compare=False, repr=False)

    def inputs(self, ram: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hasattr(native, "bike_inputs"):
            x, road, context = native.bike_inputs(
                np.ascontiguousarray(ram.reshape(-1, 2048)), self.policy.course is not None
            )
            return torch.from_numpy(x), torch.from_numpy(road), torch.from_numpy(context)
        return (*self.policy.inputs(ram), race_context(ram.reshape(-1, 2048)))

    @torch.inference_mode()
    def prior(self, ram: np.ndarray) -> tuple[int, np.ndarray]:
        pad, scores = self.policy(*self.inputs(ram)[:2])
        return 1 + int(pad.argmax()), (scores[0] / 2).softmax(0).numpy()

    @torch.inference_mode()
    def values(self, states: list[np.ndarray]) -> list[float]:
        ram = states[0][None] if len(states) == 1 else np.stack(states)
        x, road, context = self.inputs(ram)
        if len(states) != 1:
            return self.continuation(x, road, context).tolist()
        # A batch and a single row can use different GEMM kernels. Only reuse
        # singleton predictions, with every input to the value head in the key.
        key = x.numpy().tobytes(), road.numpy().tobytes(), context.numpy().tobytes()
        if (value := self.cache.get(key)) is None:
            value = self.continuation(x, road, context).item()
            if len(self.cache) >= 512:
                self.cache.clear()
            self.cache[key] = value
        return [value]


@lru_cache(maxsize=1)
def actor(folder: Path) -> Actor:
    head = Prediction()
    head.load_state_dict(torch.load(folder / "prediction.pt", map_location="cpu", weights_only=True))
    net = load(folder / "policy.pt")
    module = Continuation(net, head.eval()).eval()
    example_ram = np.zeros((1, 2048), np.uint8)
    example = (*net.inputs(example_ram), race_context(example_ram))
    with torch.inference_mode():
        graph = torch.jit.trace(module, example, check_trace=False)
        return Actor(net, head, torch.jit.freeze(graph, optimize_numerics=False))


@dataclass(slots=True)
class Node:
    snapshot: bytes | None
    ram: np.ndarray
    action: Action = (0, 0)
    reward: float = 0.0
    outcome: Outcome = Outcome.CUTOFF
    rank: int = 0
    clean: bool = True
    index: int = -1
    visits: int = 0
    total: float = 0.0
    best: float = -math.inf
    children: dict[int, Node] = field(default_factory=dict)

    def update(self, score: float) -> None:
        self.visits += 1
        self.total += score
        self.best = max(self.best, score)

    def select(self, rng: random.Random, prior: np.ndarray | None = None) -> int:
        if prior is not None:
            bonus = 46 * math.sqrt(self.visits)
            return max(
                self.children,
                key=lambda i: (
                    self.children[i].total / self.children[i].visits
                    + bonus * float(prior[i]) / (1 + self.children[i].visits)
                ),
            )
        if len(self.children) < min(WIDTH, 1 + math.ceil(math.sqrt(self.visits))):
            return rng.choice([i for i in range(WIDTH) if i not in self.children])
        bonus = 18 * math.sqrt(math.log(self.visits))
        return max(
            self.children,
            key=lambda i: self.children[i].total / self.children[i].visits + bonus / math.sqrt(self.children[i].visits),
        )


class Ledger:
    def __init__(self) -> None:
        n = math.ceil(LIMIT / PERIOD)
        self.transitions = Transitions()
        self.trace = np.zeros((n, SIMULATIONS), TRACE)
        self.indices = np.full((n, SIMULATIONS, DEPTH), -1, np.int32)
        self.values = np.zeros_like(self.indices, np.float32)
        self.outcomes = np.zeros(self.trace.shape, np.uint8)
        self.ranks = np.zeros_like(self.outcomes)
        self.states = np.empty((n * (1 + WIDTH + SIMULATIONS), 2048), np.uint8)
        self.size = 0
        self.visits = np.zeros((n, WIDTH), np.uint8)
        self.recommended = np.zeros(n, np.uint8)
        self.policy = np.zeros(n, np.uint8)

    def record(self, step: int, trial: int, path: list[Node], estimate: float) -> None:
        leaf = path[-1]
        end = leaf.outcome
        terminal = end in (Outcome.FIRST, Outcome.LOWER)
        score = leaf.reward + 23 * (3.25 if terminal else speed(leaf.ram))
        # Never back up a network estimate across a crash or the game's results screen.
        utility = score
        if end == Outcome.CUTOFF:
            utility += VALUE_SCALE * (estimate - 0.75)
        elif end == Outcome.FIRST:
            utility += 80 * finish_reward(leaf.rank, leaf.clean)
        elif end == Outcome.LOWER:
            utility -= 25
        row = self.trace[step, trial]
        row["score"], row["value"], row["utility"] = score, estimate, utility
        row["clean_first"] = end == Outcome.FIRST and leaf.clean
        self.outcomes[step, trial] = end
        self.ranks[step, trial] = leaf.rank
        for depth, (parent, child) in enumerate(zip(path[:-1], path[1:], strict=True)):
            if parent.index < 0:
                parent.index = self.size
                self.states[self.size] = parent.ram
                self.size += 1
            row["inputs"][depth] = child.action
            self.indices[step, trial, depth] = parent.index
            # The regression target is measured progress. Never train the head to reproduce its own bonus.
            self.values[step, trial, depth] = score - parent.reward
        for node in path:
            node.update(utility)


def rollout(
    sim: Game, transitions: Transitions, root: Node, opening: Action, rng: random.Random, *, matched: bool
) -> list[Node]:
    path = [root]
    for depth in range(DEPTH):
        parent = path[-1]
        if parent.outcome != Outcome.CUTOFF:
            break
        if depth == 0:
            action = opening
        else:
            steer = 0 if matched or not parent.children else parent.select(rng)
            action = (throttle(parent.ram), steer)
        if action[1] not in parent.children:
            end, gain, outcome, clean = transitions.advance(
                sim, parent.snapshot, action, DEPTH - depth, int(parent.ram[0x12])
            )
            parent.children[action[1]] = Node(
                end.state, end.ram, action, parent.reward + gain, outcome, end.rank, parent.clean and clean
            )
        path.append(parent.children[action[1]])
    return path


def value_reversals(trace: np.ndarray, outcomes: np.ndarray, choices: np.ndarray) -> np.ndarray:
    raw = np.where(outcomes == Outcome.CUTOFF, trace["score"], trace["utility"])
    # Compare actions on the same visited paths. An action can reach the same best score on a later visit.
    actions = trace["inputs"][:, :, 0, 1]
    peaks = np.full((len(trace), WIDTH), -np.inf)
    utilities = peaks.copy()
    rows = np.arange(len(trace))
    np.maximum.at(peaks, (rows[:, None], actions), raw)
    np.maximum.at(utilities, (rows[:, None], actions), trace["utility"])
    tied = peaks >= peaks.max(1, keepdims=True) - 1e-4
    other = np.where(tied, utilities, -np.inf).max(1)
    return ~tied[rows, choices] & (utilities[rows, choices] > other + 1e-4)


def decide(
    env: Game, sim: Game, model: Actor, rng: random.Random, log: Ledger, step: int, *, clean: bool, explore: bool = True
) -> tuple[Action, bool]:
    state = (
        env.search_state()
        if hasattr(sim, "bike_segment") and hasattr(env, "search_state")
        else env.save_state().tobytes()
    )
    root = Node(state, env.ram_buffer().copy(), clean=clean)
    pad, prior = model.prior(root.ram)
    log.policy[step] = prior.argmax()
    if explore:
        noise = np.array([rng.gammavariate(0.3, 1) for _ in STEERING])
        prior = 0.80 * prior + 0.20 * noise / noise.sum()

    def backup(paths: list[list[Node]], start: int) -> None:
        live = [path[-1].ram for path in paths if path[-1].outcome == Outcome.CUTOFF]
        estimates = iter(model.values(live) if live else [])
        for i, path in enumerate(paths, start):
            value = next(estimates) if path[-1].outcome == Outcome.CUTOFF else 0.0
            log.record(step, i, path, value)

    # The first wave covers every steering input under matched, neutral continuations.
    backup([rollout(sim, log.transitions, root, (pad, steer), rng, matched=True) for steer in range(WIDTH)], 0)
    for i in range(WIDTH, SIMULATIONS):
        steer = root.select(rng, prior)
        backup([rollout(sim, log.transitions, root, (pad, steer), rng, matched=False)], i)
    log.visits[step] = [child.visits for child in root.children.values()]
    best = max(root.children, key=lambda a: root.children[a].best)
    log.recommended[step] = best
    if explore and rng.random() < EXPLORE:
        choices = [a for a, child in root.children.items() if a != best and child.best >= root.children[best].best - 18]
        if choices:
            return (pad, rng.choice(choices)), True
    return (pad, best), False
