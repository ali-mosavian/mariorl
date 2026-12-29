"""Fit short opening responses to the first round of forecast-assisted self-play."""

from __future__ import annotations

import argparse
from collections import Counter
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import LEVELS
from mario_rl.mcts.response_fit import Opening
from mario_rl.mcts.response_fit import follow
from mario_rl.mcts.response_fit import offset
from mario_rl.mcts.response_fit import positions
from mario_rl.mcts.response_fit import repair_launch
from mario_rl.mcts.response_fit import synchronize
from mario_rl.mcts.rollout import decode
from mario_rl.models.reaction import MOTION_FIELDS
from mario_rl.models.reaction import responses
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save


def library(folder: Path) -> tuple[list[Opening], dict[int, list[str]], dict]:
    stage = folder / "round-001"
    forecast = stage / "forecast.json"
    guides = read(forecast)
    games = stage / "games"
    settings = read(games / "run.json")
    cfg = read(folder / "protocol.json")
    teacher = cfg["parent"]
    if (
        settings.get("forecasts") != digest(forecast)
        or settings["checkpoint"] != teacher
        or guides["config"]["checkpoint"] != teacher
    ):
        raise ValueError("Expected first-round forecasts by the unchanged teacher")
    plans = {}
    for row in guides["rows"]:
        if row["requested"] >= 0 or row["delay"] not in cfg["train_delays"]:
            raise ValueError("Use only unperturbed training starts as references")
        if row["clear"]:
            plans[tuple(row["level"]), row["delay"]] = row["actions"]
    examples = []
    for level in LEVELS:
        choices = sorted((d, seq) for (lv, d), seq in plans.items() if lv == level and seq.startswith("0" * 76))
        if choices:
            d, seq = choices[0]
            examples.append(Opening(level, d, decode(seq), len(seq) - len(seq.lstrip("0"))))
    if not examples:
        raise ValueError("No waiting openings to fit")

    options = defaultdict(Counter)
    sources = []
    for record in read(games / "attempts.json"):
        file = games / record["file"]
        if digest(file) != record["digest"]:
            raise ValueError("Game changed")
        row = read(file)
        n = row["requested"]
        key = tuple(row["level"]), row["delay"]
        if (
            key not in plans
            or not row["clear"]
            or not row["changed"]
            or row["intended"] != 0
            or row["actions"][:n] != "0" * n
        ):
            continue
        desired = plans[key][n + 1 :]
        actual = row["actions"][n + 1 :]
        if len(actual) != len(desired):
            continue
        size = max((t + 1 for t, (a, b) in enumerate(zip(actual, desired, strict=True)) if a != b), default=0)
        if size > 14 or not desired.startswith("0" * max(12, size)):
            continue
        for trace in {actual[:size], actual[: max(size, 12)]}:
            options[row["forced"]][trace] += 1
        sources.append(record["digest"])
    lib = {}
    for act in range(1, len(BUTTONS)):
        counts = options[2] + options[4] if act in (2, 4) else options[act]
        lib[act] = [""] + sorted({k for k in counts if k}, key=lambda k: (-counts[k], len(k), k))
    return examples, lib, {"teacher": teacher, "forecast": digest(forecast), "sources": sources}


def initial(
    example: Opening, target: int | None, library: dict[int, list[str]], paths: dict[int, dict[int, str]]
) -> dict:
    lead = 16
    env = example.before(lead)
    state = env.save_state()
    plan = example.plan[example.launch - lead : example.launch + 36]
    ref = follow(env, state, plan)
    if ref is None:
        return {}
    group = {}
    for action, options in library.items():
        candidates = paths.get(action, {})
        choices = sorted(candidates.values(), key=lambda x: (len(x), x))
        if target in candidates:
            choices.insert(0, candidates[target])
        fit = synchronize(env, state, ref, plan, action, choices + options, lead)
        if fit is not None:
            group[action] = fit
    return group


def fit(folder: Path, output: Path, workers: int) -> None:
    examples, options, meta = library(folder)
    output.mkdir(exist_ok=True, parents=True)
    metadata = output / "sources.json"
    if metadata.exists() and read(metadata) != meta:
        raise ValueError("Another set of games was used here")
    save(metadata, meta)
    goals = {e.level: offset(e) for e in examples}
    targets = {d for d in goals.values() if d is not None}
    base = examples[0]
    env = base.before(base.launch - 64)
    state = env.save_state()
    paths = {a: positions(env, state, a, targets) for a in (1, 2, 3, 4, 6)}
    data = {"teacher": meta["teacher"], "forecast": meta["forecast"], "fields": MOTION_FIELDS, "responses": {}}
    with ProcessPoolExecutor(workers) as pool:
        running = {e.level: pool.submit(initial, e, goals[e.level], options, paths) for e in examples}
        for level, task in running.items():
            data["responses"]["%d-%d" % level] = task.result()
        print("Aligned after launch", len(responses(data)), flush=True)
        save(output / "predictor.json", data)
        second = {}
        for example in examples:
            name = "%d-%d" % example.level
            for action, controls in options.items():
                if action not in data["responses"][name]:
                    choices = list(dict.fromkeys(["", *paths.get(action, {}).values(), *controls]))
                    second[name, action] = pool.submit(repair_launch, example, action, choices)
        for (name, action), task in second.items():
            if result := task.result():
                data["responses"][name][action] = result
    print("With launch repairs", len(responses(data)), flush=True)
    save(output / "predictor2.json", data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    fit(args.experiment, args.output, args.workers)


if __name__ == "__main__":
    main()
