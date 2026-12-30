"""Generate the search corpus and the two live campaigns in dependency order."""

from concurrent.futures import as_completed

from .demos import campaign
from .demos import teacher
from .game import LEVELS
from .practice import practice
from .runtime import Run
from .runtime import write_json


def generate(run: Run) -> None:
    with run.stage("MCTS and demonstration replay"):
        out = run.out
        jobs = {run.submit(teacher, out, level): level for level in LEVELS}
        trials = {}
        manifest = []
        for job in as_completed(jobs):
            level = jobs[job]
            stats = job.result()
            manifest.append(stats)
            if level != (1, 2):
                trials[level] = run.submit(practice, out, level)
            print(f"Teacher {stats['level']} ready, {len(manifest)}/32", flush=True)
        write_json(out / "teacher.json", sorted(manifest, key=lambda row: row["level"]))
        base = run.submit(campaign, out, None)
        base.result()
        trials[1, 2] = run.submit(practice, out, (1, 2))
        trials[1, 1].result()
        run.map(campaign, [(out, 0), (out, 1)])
        count = sum(job.result() for job in trials.values())
        print(f"Practice {count} verified starts", flush=True)
