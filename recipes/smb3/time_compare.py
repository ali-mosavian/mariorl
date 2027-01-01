"""Compare greedy runs on matched starts. Separate unreached interventions from played mistakes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from recipe_io import read

from mario_rl.runtime import write_json


def index(rows: list[dict]) -> dict:
    result = {(r["course"], r["delay"], r["mistake"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Repeated evaluation start")
    return result


def compare(a: list[dict], b: list[dict]) -> tuple[dict, list[dict]]:
    old, new = index(a), index(b)
    if old.keys() != new.keys():
        raise ValueError("Evaluations have different starts")
    results = []
    for key, before in old.items():
        name, delay, mistake = key
        after = new[key]

        def score(row: dict, forced: bool = mistake is not None) -> str:
            return row["result"] if not forced or row["changed"] else "UNREACHED"

        results.append(dict(course=name, delay=delay, mistake=mistake, before=score(before), after=score(after)))
    played = [r for r in results if "UNREACHED" not in (r["before"], r["after"])]
    return dict(
        trials=len(results),
        matched=len(played),
        before=sum(r["before"] == "WIN" for r in played),
        after=sum(r["after"] == "WIN" for r in played),
        gained=sum(r["before"] != "WIN" and r["after"] == "WIN" for r in played),
        lost=sum(r["before"] == "WIN" and r["after"] != "WIN" for r in played),
    ), results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    metrics = {}
    with (args.out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("split", "course", "delay", "mistake", "before", "after"), lineterminator="\n"
        )
        writer.writeheader()
        for split in read(args.after / "summary.json"):
            name = split + ".json"
            metrics[split], rows = compare(read(args.before / name), read(args.after / name))
            writer.writerows(dict(r, split=split) for r in rows)
            print(split, metrics[split])
    write_json(args.out / "paired.json", metrics)


if __name__ == "__main__":
    main()
