"""Fit two recovery policies on the same self-play examples and optimizer steps."""

from __future__ import annotations

import argparse
import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from mario_rl.models.level_policy import load_policy
from mario_rl.models.level_policy import policy_inputs
from mario_rl.models.recovery import ACTIONS
from mario_rl.models.recovery import KEEP
from mario_rl.models.recovery import Correction
from mario_rl.models.recovery import RecoveryPolicy
from mario_rl.models.recovery import apply_correction
from mario_rl.models.recovery import features
from mario_rl.training.interventions import seed_for
from mario_rl.training.recovery_data import Arrays
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_eval import write_csv

ARMS = ("policy", "risk")
WIDTH = 192
HISTORY_ROUNDS = 12


@dataclass(frozen=True, slots=True)
class Samples:
    data: Tensor
    base: Tensor
    target: Tensor
    roots: Tensor
    value: Tensor
    risk: Tensor

    def labels(self) -> Tensor:
        return torch.where(self.target == self.base, KEEP, self.target)


def controls(previous: np.ndarray) -> np.ndarray:
    return np.eye(ACTIONS + 1, ACTIONS, dtype=np.float32)[previous]


@torch.no_grad()
def encode(policy: RecoveryPolicy, a: Arrays, device: str) -> Samples:
    data, choices = [], []
    for offset in range(0, len(a["ram"]), 2048):
        s = slice(offset, offset + 2048)
        previous = controls(a["previous"][s])
        inputs = policy_inputs(policy, a["ram"][s], previous)
        x = torch.from_numpy(inputs).to(device)
        past = torch.from_numpy(previous).to(device)
        score = policy.base(x[:, : policy.backbone.fc1.in_features], past)
        block, base = features(x, past, score)
        data.append(block)
        choices.append(base)
    return Samples(
        torch.cat(data),
        torch.cat(choices),
        torch.as_tensor(a["target"], device=device, dtype=torch.long),
        torch.as_tensor(a["root"], device=device, dtype=torch.bool),
        torch.as_tensor(a["value"], device=device, dtype=torch.float),
        torch.as_tensor(a["risk"], device=device, dtype=torch.float),
    )


def dataset(policy: RecoveryPolicy, files: list[Path], device: str) -> tuple[Samples, int]:
    parts = []
    for file in files:
        with np.load(file) as raw:
            parts.append(encode(policy, dict(raw), device))
    clean = len(parts[0].target)
    if clean == 0 or not torch.equal(parts[0].base, parts[0].target):
        mismatch = int((parts[0].base != parts[0].target).sum())
        raise ValueError(f"{mismatch} rehearsal controls differ from the original policy")
    return Samples(*(torch.cat([getattr(p, name) for p in parts]) for name in Samples.__dataclass_fields__)), clean


def outcome_loss(scores: Tensor, targets: Tensor) -> Tensor:
    # Failed searches can be censored. Only observed outcomes carry a gradient.
    known = targets >= 0
    loss = F.binary_cross_entropy_with_logits(scores, targets.clamp_min(0), reduction="none")
    return (loss * known).sum() / known.sum().clamp_min(1)


def objectives(
    output: tuple[Tensor, Tensor, Tensor], policy_targets: Tensor, value: Tensor, risk: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    actions, q, hazard = output
    n = len(policy_targets)
    return F.cross_entropy(actions[:n], policy_targets), outcome_loss(q[n:], value), outcome_loss(hazard[n:], risk)


@torch.no_grad()
def margins(model: Correction, data: Tensor, base: Tensor) -> Tensor:
    logits = torch.cat([model(x)[0] for x in data.split(8192)])
    alt = logits[:, :ACTIONS].scatter(1, base[:, None], -torch.inf)
    return alt.amax(1) - logits[:, KEEP]


def sample(pool: Tensor, size: int, generator: torch.Generator) -> Tensor:
    return pool[torch.randint(len(pool), (size,), device=pool.device, generator=generator)]


def train(
    models: dict[str, Correction],
    samples: Samples,
    clean: int,
    steps: int,
    seed: int,
) -> tuple[list[dict], dict]:
    x = samples.data
    targets = samples.labels()
    indices = torch.arange(len(x), device=x.device)
    repairs = indices[(targets >= 0) & (targets != KEEP)]
    preserve = indices[:clean]
    support = indices[(targets == KEEP) & (indices >= clean)]
    roots = indices[samples.roots]
    if not (len(roots) == len(samples.value) == len(samples.risk) and len(roots)):
        raise ValueError("No complete self-play roots to train on")
    if not len(repairs):
        repairs = support
    if not len(support):
        support = preserve
    if not len(repairs):
        raise ValueError("No winning self-play controls")
    root_index = indices[: len(roots)]
    opt = {arm: torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01) for arm, net in models.items()}
    sched = {arm: torch.optim.lr_scheduler.CosineAnnealingLR(o, steps, eta_min=0.00008) for arm, o in opt.items()}
    rng = torch.Generator(device=x.device).manual_seed(seed)
    trace = []
    hard = preserve
    batches = hashlib.sha256()
    draws = []
    for step in range(1, steps + 1):
        # Mine near mistakes from the control alone so the failure targets cannot affect its minibatches.
        if step > 1 and step % 100 == 1:
            hard = margins(models["policy"], x[:clean], samples.base[:clean]).topk(min(clean, 1024)).indices
        rows = torch.cat(
            [sample(pool, n, rng) for pool, n in ((repairs, 96), (support, 176), (preserve, 128), (hard, 48))]
        )
        selected = sample(root_index, 96, rng)
        ids = torch.cat((rows, roots[selected]))
        draws.append(ids)
        data = x[ids]
        truth = targets[rows]
        values = samples.value[selected]
        hazard = samples.risk[selected]
        for arm, net in models.items():
            opt[arm].zero_grad(set_to_none=True)
            policy, q, death = objectives(net(data), truth, values, hazard)
            loss = policy if arm == "policy" else policy + 0.35 * (q + death)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt[arm].step()
            sched[arm].step()
            if step == 1 or step % 100 == 0 or step == steps:
                trace.append(
                    {
                        "step": step,
                        "arm": arm,
                        "policy": float(policy.detach()),
                        "finish": float(q.detach()) if arm == "risk" else None,
                        "death": float(death.detach()) if arm == "risk" else None,
                    }
                )
    batches.update(torch.stack(draws).cpu().numpy().tobytes())
    return trace, {
        "batch_sha256": batches.hexdigest(),
        "steps": steps,
        "clean": clean,
        "decisions": int((targets >= 0).sum()) - clean,
        "repairs": int(((targets >= 0) & (targets != KEEP)).sum()),
        "roots": len(roots),
        "finishes": int((samples.value == 1).sum()),
        "losses": int((samples.value == 0).sum()),
        "censored": int((samples.value < 0).sum()),
        "short_deaths": int((samples.risk == 1).sum()),
    }


@torch.no_grad()
def calibrate(net: Correction, samples: Samples, clean: int) -> dict:
    delta = margins(net, samples.data, samples.base)
    # Keep every original training control, including complete title-to-ending games.
    margin = max(0.0, float(delta[:clean].max()) + 0.05)
    score = torch.cat([net(x)[0] for x in samples.data.split(8192)])
    actual = apply_correction(score, samples.base, margin).argmax(1)
    if not torch.equal(actual[:clean], samples.target[:clean]):
        raise RuntimeError("The controller broke clean rehearsal")
    changes = samples.base != actual
    correct = actual == samples.target
    known = samples.target >= 0
    return {
        "margin": margin,
        "changes": int((changes & known).sum()),
        "right_changes": int((changes & correct).sum()),
        "unknown_changes": int((changes & ~known).sum()),
    }


def training_files(folder: Path, number: int) -> list[Path]:
    rounds = range(max(1, number - HISTORY_ROUNDS + 1), number + 1)
    movement = folder / "movement-protocol.json"
    later = movement.exists() and number > read(movement)["config"]["after"]
    clean = "moving-preservation.npz" if later else "preservation.npz"
    return [folder / "baseline" / clean] + [folder / f"round-{i:03d}/training.npz" for i in rounds]


def fit(parent: Path, folder: Path, number: int, steps: int, device: str) -> dict:
    if number < 1 or steps < 1:
        raise ValueError("Positive round and update counts required")
    protocol = read(folder / "protocol.json")
    if digest(parent) != protocol["parent"]:
        raise ValueError("The original teacher changed")
    output = folder / f"round-{number:03d}"
    previous = folder / f"round-{number - 1:03d}"
    sources = {arm: previous / arm / "ram.pt" if number > 1 else parent for arm in ARMS}
    files = training_files(folder, number)
    seed = seed_for(protocol["seed"], "optimize", number)
    spec = {
        "round": number,
        "steps": steps,
        "seed": seed,
        "parents": {a: digest(p) for a, p in sources.items()},
        "sources": [digest(p) for p in files],
        "base": protocol["parent"],
    }
    for file, h in zip(files, spec["sources"], strict=True):
        if read(file.with_suffix(".json"))["sha256"] != h:
            raise ValueError(f"Corrupt training data {file}")
    stats = output / "training-result.json"
    if stats.is_file():
        saved = read(stats)
        if saved["config"] != spec or any(digest(output / a / "ram.pt") != saved["models"][a]["sha256"] for a in ARMS):
            raise ValueError("Existing experiment has different data, settings or weights")
        return saved
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    base = load_policy(str(parent), device)
    if isinstance(base, RecoveryPolicy):
        raise ValueError("Start with a pretrained level policy")
    initial = Correction(WIDTH)
    models = {arm: copy.deepcopy(initial).to(device) for arm in ARMS}
    if number > 1:
        for arm, source in sources.items():
            prior = torch.load(source, map_location="cpu", weights_only=True)
            if (prior.get("arm"), prior.get("updates"), prior.get("teacher_sha256")) != (
                arm,
                steps * (number - 1),
                spec["base"],
            ):
                raise ValueError("Broken policy lineage")
            models[arm].load_state_dict(prior["recovery"]["weights"])
    embed = RecoveryPolicy(base, initial, 0, False)
    samples, clean = dataset(embed, files, device)
    trace, report = train(models, samples, clean, steps, seed)
    print("Matched updates", report, flush=True)
    write_csv(output / "losses.csv", trace)
    result = {"config": spec, "training": report, "models": {}}
    for arm, net in models.items():
        calibration = calibrate(net, samples, clean)
        state = {
            "width": base.backbone.fc1.out_features,
            "model": base.state_dict(),
            "timer_from_first_idle": base.timer_from_first_idle,
            "teacher_sha256": protocol["parent"],
            "parent_sha256": spec["parents"][arm],
            "updates": steps * number,
            "arm": arm,
            "batch_sha256": report["batch_sha256"],
            "recovery": {
                "width": net.width,
                "weights": net.state_dict(),
                "estimates": arm == "risk",
                "margin": calibration["margin"],
            },
        }
        path = output / arm / "ram.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)
        result["models"][arm] = {**calibration, "sha256": digest(path)}
        print("Calibrated", arm, calibration, flush=True)
    save(stats, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("number", type=int)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.parent, args.experiment, args.number, args.steps, args.device)


if __name__ == "__main__":
    main()
