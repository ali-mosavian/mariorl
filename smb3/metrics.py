"""Report first-life returns and distinguish scheduled errors from actual interventions."""

from collections import Counter

from mario_rl.outcomes import Result


def summarize(rows: list[dict]) -> dict:
    counts = Counter(row["result"] for row in rows)
    won, died = counts[Result.WIN.name], counts[Result.DEATH.name]
    return dict(
        wins=won,
        trials=len(rows),
        deaths=died,
        unfinished=len(rows) - won - died,
        reward=(won - died) / len(rows) if rows else None,
    )


def by_course(rows: list[dict]) -> dict:
    return dict(
        **summarize(rows),
        by_course={
            name: summarize([r for r in rows if r["course"] == name])
            for name in dict.fromkeys(r["course"] for r in rows)
        },
    )


def scores(rows: list[dict]) -> dict:
    result = by_course(rows)
    planned = [r for r in rows if r.get("mistake") is not None]
    if planned:
        changed = [r for r in planned if r["changed"]]
        result["recovery"] = dict(**by_course(changed), unreached=len(planned) - len(changed))
        result["clean"] = by_course([r for r in rows if r.get("mistake") is None])
    return result
