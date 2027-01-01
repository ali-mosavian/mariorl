# SMB3 training

The input is a matching local ROM, the pinned code and the plans in this directory. The plans contain seeds, per-stream budgets, manually selected room goals and the order in which training data became available. No recorded controls or saved states are inputs. The 105-course score measures independent first-life starts. A full campaign is a separate test.

## Setup

Use a full Git checkout with the pinned emulator submodule. On each host, set `SMB3_ROM` to an absolute path. Set `WORK` to a new absolute work directory. Use the same revision on both hosts. The setup script exports pinned snapshots for the original teacher, the initial self-play and the first clock implementation. Keep each Python module and its native binding together.

```sh
git submodule update --init
make setup
export REPO="$PWD" R="$PWD/recipes/smb3" PATH="$PWD/.venv/bin:$PATH"
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH="$R:$REPO:$REPO/build"
python -m pytest -q "$R/tests"
bash "$R/prepare.sh" "$WORK"
cd "$WORK"
export OLD="$WORK/original" CLOCK="$WORK/clock"
export FIRST="$OLD/recipes/smb3"
export PYTHONPATH="$FIRST:$OLD:$OLD/build"
```

The two-host layout uses a CUDA learner and a second Linux worker. Set `HOST` to the learner's private address and `KEY` to the absolute path of a protected file with the same random hex secret on each host. Use a private network. The transport authenticates requests and relies on the network for encryption.

## Teacher and imitation

Replay with the measured frame budgets. A wall clock cutoff would change the dataset. For a Linux-only run use all 56 streams on the learner or split contiguous ranges with `--streams FIRST STOP` and combine them with `merge_teacher.py`. The two-step example below works in one directory.

```sh
python "$FIRST/imitation.py" --out result
python "$FIRST/trace_fingerprints.py" result/beam300-data signatures.json 2000001
```

The historical teacher generated streams 0–47 on x86-64 and 48–55 on Apple Silicon. It recorded 3,232 episodes, 1,621 wins and 8,445,563 visits. The SHA-256 of the sorted pool of decoded fingerprints was `b5fcd0205a4e8b66de0ac41ed6483993dea24f1183dd9a248634b9063b94f7b4`. Linux alone changed four teacher trajectories. For mixed captures use the same plan on each machine, combine the two stream directories into `result/beam300-data`, then pass `--collected` to `imitation.py`. The hashes in `plans/expected.json` refer to the historical run. Hardware and library differences can change later decisions even at fixed seeds.

## Distributed collection

Run the learner first. For each collection use a fresh output directory per role. The role names select deterministic partitions. The third partition retains its historical name `mac` and can run on the learner. No third machine is needed. Use these commands for the first collection in separate terminals with the same environment as above.

```sh
# Learner
python "$FIRST/selfplay.py" --bind "$HOST" --key-file "$KEY" --out result/selfplay

# Learner machine
python "$FIRST/distributed.py" --host "$HOST" --key-file "$KEY" --role trainer --workers 32 --out train-main
python "$FIRST/distributed.py" --host "$HOST" --key-file "$KEY" --role mac --workers 6 --out train-extra
# Second Linux machine
python "$FIRST/distributed.py" --host "$HOST" --key-file "$KEY" --role peer --workers 16 --out train-peer
```

The first 100M frames update the policy and value together. The next 400M refresh value and action outcomes every 10M and update the policy every 100M. All evaluated search branches count. The frame budget includes collection, exploration and verification. Learner tests have their own meter.

## Search curriculum and recovery

Run the following on the learner from `$WORK`. The early World 1 teacher measured horizontal stalls. Its historical module is used only for that collection. The later teacher also tracks vertical motion.

```sh
export PYTHONPATH="$R:$OLD:$OLD/build"
cd "$WORK/result/selfplay"
PYTHONPATH="$WORK/world1:$PYTHONPATH" python -m smb3.teacher --attempts 32 --workers 8 --seed 42 --out world1-teacher
python "$R/seed_search.py" --plan "$R/plans/seed-search.json" --workers 8 --out rebuilt
python "$R/curriculum.py" front1m --workers 7
for stage in routes rooms frontier goals timing campaign; do
    bash "$R/stages.sh" "$stage" || exit 1
done
```

The curriculum advances through verified room prefixes. It replays every winning course before admitting a policy target. A losing search still supplies branch outcomes. The timing stage cross-plays training starts only. The campaign stage protects those choices while learning a continuous World 1.

Generate recovery pairs in the same directory. The three commands can run sequentially on Linux. For each intervention the actor and the prior controller sequence start from the same perturbed state. Both outcomes train the auxiliary heads. Only successful continuations supply imitation targets. The forced input is excluded.

```sh
python "$R/repair_data.py" live-e/policy.pt complete105 equal-t 32 0 4 7
python "$R/repair_data.py" live-e/policy.pt complete105 equal-o 16 4 2 7
python "$R/repair_data.py" live-e/policy.pt complete105 equal-m 8 6 1 7
bash "$R/stages.sh" recovery
python "$R/evaluate_frozen.py" --fit recovered105 --workers 32 --out recovered105/trials
```

A fresh Linux rerun reproduced all 3,232 teacher attempts and the 69/105 imitation policy. The first 26 checkpoints matched exactly. Replacing the Mac worker changed some floating-point values in the fourth round. All 603 action sequences and visit records in that batch still matched. The first 500M ended at 69/105 on Linux.

The goals stage retries missing courses with additional searches. If the policy loses a World 1 course, the campaign and recovery stages refit the standard starts before restoring the timing examples. Repeating those stages from the regenerated 105-course model reproduced the final weights. The greedy network cleared 105/105 independent starts and nine World 1 courses from power-on in 23,687 frames.

The original imitation policy cleared 69/105. The first 500M reached 70. Further seeded searches, intermediate goals, rehearsal and recovery training reached 105/105. [Per-level checks](reference/levels.csv) distinguish the individual starts from the continuous game. In a separate playthrough MCTS with the policy and value heads plus a map controller cleared 103 encounters on one life. Two optional fights were skipped. The network alone was also verified from power-on through World 1.

## Time bonus

A verified clear earns 1 plus 0.001 per timer unit left. Death earns −1. Other endings earn zero. Rendered verification must agree with the simulated result. The bounded value head receives scaled positive scores.

Each sweep gives one complete trial to all 105 courses and one extra to the longest quarter. The rank averages gameplay frames in the latest greedy policy with the median of up to five recent wins. Until the first win it uses the greedy policy alone. Physical search cost controls worker placement only.

Base trials rotate through standard and two varied starts, with occasional wrong inputs. The extra trial uses the opposite start type. Each trial ends at clear, death, stall or 12,000 gameplay frames. All branches with outcomes train the auxiliary heads after each sweep. Each 100M policy review and the 500M stop wait for a full sweep. A candidate must preserve all standard clears, timer ticks and gameplay frames per course. Faster routes may include a wait in whole decisions.

For each run, join the same three logical roles with fresh output directories and the matching environment. Use `$R/distributed.py` for all clock runs. On each host set the same search revision via `PYTHONPATH`. The current code can run directly from any complete actor with its protected examples. The following commands preserve the order of the historical runs.

```sh
cd "$WORK"
BASE="$WORK/result/selfplay"
export PYTHONPATH="$R:$CLOCK:$CLOCK/build"
start_clock_run() {
    local run=$1 model=$2
    shift 2
    mkdir "$run" || return 1
    ln -s "$BASE/protected-c" "$run/anchors" || return 1
    python "$R/time_eval.py" --model "$model" --out "$run/zero" || return 1
    python "$R/time_run.py" --bind "$HOST" --key-file "$KEY" --actor "$model" --out "$run/training" "$@"
}
start_clock_run clock-first "$BASE/recovered105/policy.pt" --fixed-frames
python "$R/time_export.py" --run clock-first/training --out clock-first/selected
python "$R/evaluate_frozen.py" --fit clock-first/selected --workers 32 --out clock-first/trials
START="$WORK/clock-first/selected/policy.pt"
start_clock_run early "$START" --through-sweep 10
```

The first run used fixed worker quotas. Interrupted attempts provided branch targets but did not count as complete trials. During the next ten sweeps, a temporary combat flag could stop the timer early on two courses. Switch both hosts to the current implementation. Replay the prefix to correct route selection without retraining its ten updates. The continuation starts at sweep 11.

```sh
export PYTHONPATH="$R:$REPO:$REPO/build"
python "$R/resume_clock.py" --source early/training --actor "$START" --out resumed --through 10 --workers 32
ln -s "$BASE/protected-c" resumed/anchors
python "$R/time_run.py" --bind "$HOST" --key-file "$KEY" --actor "$START" --out resumed/training
```

For a fresh run with the fixes from the beginning, use `start_clock_run resumed "$START"` under the current implementation instead of generating and resuming the prefix. In a separate terminal, use `--watch` on the report command after the learner writes `run.json`. Preserve file timestamps when copying a run. Elapsed time includes restarts. Session timing excludes gaps between dispatches across restarts.

```sh
python "$R/time_report.py" --run resumed/training --zero resumed/zero --out resumed/report
python "$R/time_export.py" --run resumed/training --out resumed/selected
python "$R/verify.py" resumed/selected resumed/verification 32 0
python "$R/evaluate_frozen.py" --fit resumed/selected --workers 32 --out resumed/trials
python "$R/time_compare.py" --before clock-first/trials --after resumed/trials --out resumed/report
```

The resumed run kept 105/105 standard clears and saved 254 gameplay frames across six courses. On 1,020 matched wrong inputs it gained nine clears, while unseen short delays fell from 82 to 64 out of 1,050. The 105-start test does not guarantee recovery or a continuous campaign.
