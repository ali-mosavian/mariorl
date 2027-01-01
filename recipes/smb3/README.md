# SMB3 training

Use the repository's pinned emulator, a local matching ROM and a fresh output directory. Set `SMB3_ROM` before starting. Run from the repository root on every host.

```sh
make setup
export PATH="$PWD/.venv/bin:$PATH"
export R="$PWD/recipes/smb3"
export PYTHONPATH="$R:$PWD:$PWD/build"
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q "$R/tests"
```

## Initial search

Budget each random stream by its original frame count. A new wall-clock cutoff changes the data. Use Linux x86-64 for streams 0–47 and Apple Silicon for streams 48–55. Floating point differences in the search affected four trajectories when all streams ran on Linux.

```sh
# Linux
python "$R/repeat_teacher.py" --plan "$R/plans/teacher-budget.json" --workers 32 --streams 0 48 --out teacher-linux
# Apple Silicon
python "$R/repeat_teacher.py" --plan "$R/plans/teacher-budget.json" --workers 8 --streams 48 56 --out teacher-apple
```

Gather both directories on the CUDA learner. The reference has 3,232 episodes, 1,621 wins and 8,445,563 visits. The SHA-256 of the sorted pool of decoded fingerprints is `b5fcd0205a4e8b66de0ac41ed6483993dea24f1183dd9a248634b9063b94f7b4`.

```sh
python "$R/merge_teacher.py" --out result/beam300-data teacher-linux teacher-apple
python "$R/trace_fingerprints.py" result/beam300-data signatures.json 2000001
python "$R/imitation.py" --out result --collected
```

## First 500M frames

Start the learner, then join once per role. Set `HOST` to the learner's private address and `KEY` to a local file with the same random hex secret on all three hosts. Use a protected private network. The transport authenticates requests and relies on the network for encryption.

```sh
python "$R/selfplay.py" --bind "$HOST" --key-file "$KEY" --out result/selfplay
# Separate processes on the learner, second Linux machine and Mac respectively
python "$R/distributed.py" --host "$HOST" --key-file "$KEY" --role trainer --workers 32 --out trainer
python "$R/distributed.py" --host "$HOST" --key-file "$KEY" --role peer --workers 16 --out peer
python "$R/distributed.py" --host "$HOST" --key-file "$KEY" --role mac --workers 8 --out mac
```

The first 100M frames update the policy and value together. The next 400M refresh value and action outcomes every 10M and update the policy every 100M. All search branches with a finished evaluation count. The frame budget includes collection, exploration and verification. Learner tests have their own meter.

## Reference results

The imitation policy cleared 69/105. The first 500M reached 70. Further seeded searches, intermediate room goals, policy rehearsal and recovery training reached 105/105. The plans record those goals and the expected checkpoint hashes. They contain no saved states or controller traces.

[Per-level checks](reference/levels.csv) distinguish the 105 individual starts from the continuous game. On the latter, MCTS with the policy and value heads plus a map controller cleared 103 encounters on one life. Two optional fights were skipped. The network alone was also verified from power-on through World 1. Its standard-start success does not generalize to all delays.

## Time-bonus continuation

The learner uses a new directory. Its two inputs are the selected policy and the training examples that must remain correct. Keep evaluation output separate from training data.

```sh
BASE="$PWD/result/selfplay"
mkdir -p clock
ln -s "$BASE/protected-c" clock/anchors
python "$R/time_eval.py" --model "$BASE/recovered105/policy.pt" --out clock/zero
python "$R/time_run.py" --bind "$HOST" --key-file "$KEY" --actor "$BASE/recovered105/policy.pt" --out clock/training
```

Join with the same three roles as before, using fresh worker output paths. After the first value update, monitor the run in a separate terminal on the learner.

```sh
python "$R/time_report.py" --run clock/training --zero clock/zero --out clock/report --watch
```

The default schedule completes one trial per course in every sweep. It gives the slowest quarter one extra trial each. Rank by the mean of the current greedy clear length and the median of up to five recent successful training clear lengths. Only gameplay frames count. Use the greedy time alone until a training clear exists. Physical search cost affects worker placement only.

The shared base trial cycles through one standard and two varied starts, with occasional wrong inputs. The extra trial uses the opposite start type. Each trial runs until clear, death, stall or the 12,000 gameplay-frame horizon, including rendered verification. The value and action outcome heads update after each sweep. Policy checks and the 500M stop occur after finishing the sweep that crosses each threshold. The report separates base attempts, extra attempts and their wins.

To reproduce the earlier time-bonus run, add `--fixed-frames` to `time_run.py`. It spent exactly 10M physical frames per batch. A worker could exhaust its quota before finishing even one long course. The learner kept evaluated branches of those interrupted attempts but excluded them from the clear rate.

A verified clear earns 1 plus 0.001 per timer unit left. Failure by death earns −1. Other endings earn zero. The clock stops at the start of the clear sequence. Rendered verification must agree with the simulated result. The bounded value head receives scaled positive scores.

Every 100M frames, train the policy on better complete runs. Preserve the campaign, timing and recovery examples. Reject a policy if any standard start loses a clear, loses a clock tick or takes more controlled frames. Allow delayed wins only if the policy can reproduce the wait in full four-frame decisions. Fewer gameplay frames can break timer ties. The original fixed-frame run enabled waits at the third policy fit and tie-breaking at the fourth, as recorded in `plans/distill.json`.

The report measures elapsed time from the first dispatched task through the last completed update, including learner restarts. The search rate only measures collection. Preserve file modification times when copying a run for timing analysis.

```sh
python "$R/time_export.py" --run clock/training --out clock/selected
python "$R/verify.py" clock/selected clock/verification 32 0
python "$R/evaluate_frozen.py" --fit clock/selected --workers 32 --out clock/trials
python "$R/time_compare.py" --before "$BASE/recovered105/trials" --after clock/trials --out clock/report
```
