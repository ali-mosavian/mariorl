"""Fit probability calibration from lagged self-play predictions without changing the controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from mario_rl.models.level_policy import load_policy
from mario_rl.models.level_policy import policy_inputs
from mario_rl.models.recovery import ACTIONS
from mario_rl.models.recovery import Correction
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_train import controls


def coefficients(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    valid = labels >= 0
    truth = labels[valid]
    if not valid.any() or truth.min() == truth.max():
        raise ValueError("Both outcomes are needed for calibration")
    z = scores[valid].astype(np.float64)
    x = np.stack((z, np.ones_like(z)), axis=1)
    fit = np.zeros(2)
    for _ in range(25):
        p = 1 / (1 + np.exp(np.clip(-(x @ fit), -60, 60)))
        grad = x.T @ (p - truth) + fit * 0.01
        hessian = x.T @ ((p * (1 - p))[:, None] * x) + np.eye(2) * 0.01
        update = np.linalg.solve(hessian, grad)
        fit -= update
        if np.max(abs(update)) < 1e-8:
            break
    if fit[0] <= 0 or not np.isfinite(fit).all():
        raise ValueError("Cannot preserve action ranking with this calibration")
    return float(fit[0]), float(fit[1])


def brier(scores: np.ndarray, labels: np.ndarray) -> float:
    known = labels >= 0
    return float(np.mean((1 / (1 + np.exp(-scores[known])) - labels[known]) ** 2))


@torch.no_grad()
def rescale(head: Correction, params: list[tuple[float, float]]) -> None:
    # Output order is eight buttons, KEEP, eight finish scores, eight death scores.
    for i, (slope, bias) in enumerate(params, 1):
        segment = slice(i * ACTIONS + 1, (i + 1) * ACTIONS + 1)
        head.out.weight[segment].mul_(slope)
        head.out.bias[segment].mul_(slope).add_(bias)


@torch.inference_mode()
def score(path: Path, sources: Path) -> tuple[np.ndarray, np.ndarray]:
    policy = load_policy(str(path), "cpu")
    with np.load(sources) as data:
        mask = data["root"]
        h = controls(data["previous"][mask])
        ram = data["ram"][mask]
        labels = np.stack((data["value"], data["risk"]), axis=-1)
    obs = policy_inputs(policy, ram, h)
    _, q, risk = policy.predict(torch.from_numpy(obs), torch.from_numpy(h))
    return np.stack((q.numpy(), risk.numpy()), axis=-1), labels


def parameters(raw: np.ndarray, labels: np.ndarray) -> list[tuple[float, float]]:
    return [coefficients(raw[:, :, i], labels[:, :, i]) for i in range(2)]


def calibrate(folder: Path, number: int) -> Path:
    if number < 2:
        raise ValueError("Need a round scored by an earlier model")
    dest = folder / f"round-{number:03d}" / "risk"
    source = dest / "ram.pt"
    previous = []
    records = []
    for n in range(2, number + 1):
        earlier = folder / f"round-{n - 1:03d}" / "risk/ram.pt"
        current = folder / f"round-{n:03d}" / "training.npz"
        info = read(current.parent / "training-result.json")["config"]
        if digest(earlier) != info["parents"]["risk"] or digest(current) != info["sources"][-1]:
            raise ValueError("Training lineage changed")
        raw, known = score(earlier, current)
        data = {"round": n, "predictions": info["parents"]["risk"], "targets": info["sources"][-1]}
        if previous:
            # At round n this transform has only seen games through n-1.
            transform = parameters(*(np.concatenate(items) for items in zip(*previous, strict=True)))
            for i, (a, b) in enumerate(transform):
                y = known[:, :, i]
                x = raw[:, :, i]
                data[("finish", "death")[i]] = {"raw": brier(x, y), "calibrated": brier(x * a + b, y)}
        previous.append((raw, known))
        records.append(data)
        print(n, data.get("finish"), data.get("death"), flush=True)
    params = parameters(*(np.concatenate(items) for items in zip(*previous, strict=True)))
    original = torch.load(source, map_location="cpu", weights_only=True)
    if (
        original["arm"] != "risk"
        or digest(source) != read(source.parent.parent / "training-result.json")["models"]["risk"]["sha256"]
    ):
        raise ValueError("Expected the matching risk policy")
    model = load_policy(str(source), "cpu")
    rescale(model.correction, params)
    original["recovery"]["weights"] = model.correction.state_dict()
    original["calibration"] = {"source": digest(source), "parameters": params}
    output = dest / "calibrated.pt"
    tmp = output.with_suffix(".tmp")
    torch.save(original, tmp)
    tmp.replace(output)
    save(dest / "calibration.json", {"scores": records, "model": digest(output), **original["calibration"]})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("number", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(calibrate(args.experiment, args.number))


if __name__ == "__main__":
    main()
