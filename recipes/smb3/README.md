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
