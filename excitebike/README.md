# Excitebike

A win requires the game's results screen to report rank 1. Second and third can advance to the next race. They earn zero wins.

## Run

Use the Linux tools in the [main setup](../README.md) and a local Excitebike ROM with SHA-256 `372654d4c62d214d92200288611ff176ae1727949c6f012e2fc95bf2452a33d7`. No Mario ROM or previous policy is needed.

```sh
git submodule update --init
uv sync --frozen
export EXCITEBIKE_ROM=/path/to/excitebike.nes
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
make bike BIKE_ARGS=--joint-rivals
make bike-verify
make bike-evaluate
make bike-recovery BIKE_ARGS=--compare
make bike-verify BIKE_MODEL=build/excitebike/recovery
make bike-confirm BIKE_MODEL=build/excitebike/recovery
make bike-confirm BIKE_MODEL=build/excitebike/recovery/control
```

Training starts in a new `BIKE_RUN` directory, defaulting to `build/excitebike`. Set `WORKERS` to change the CPU count. The commands above use a joint rival encoder to collect recovery examples and a separate prediction per rival in the final player. Omit `--joint-rivals` to use per-rival predictions in both stages. `--compare` adds a matched imitation-only control. To reuse a completed collection, set a new `BIKE_RUN` and pass `BIKE_ARGS="--source build/excitebike --compare"`.

## Teacher

Each start goes through the title and track menus. Selection A is solo. Selection B adds rivals. The teacher races both laps, waits for the game's rank, then plays the final if it qualifies.

MCTS restores FCEUmm snapshots in a separate instance. It explores nine steering options with a temperature-aware throttle, using 16 simulations and an 80-frame horizon. It scores distance and exit speed, with penalties for corrections, crashes and overheating. The best line supplies the next 16 frames of controls. Only executed inputs advance the live race.

The teacher also plays the finals consecutively after Challenge 1. It can retry a missed first during collection. Practice races include three randomly timed four-frame steering mistakes. Every demonstration must reproduce the observed RAM, time and rank in a rendered replay from power-on.

## Student

Imitation labels come from first-place races. Forced inputs are excluded. All simulated paths, including those from races that lost, supply action-conditioned outcomes and value targets at every decision. Shared prefixes reuse RAM. Repeat visits still count.

Each observed outcome has equal total weight in the value and outcome losses. Within an outcome each simulation has equal weight, divided among its decisions. A live cutoff teaches progress. A finish teaches the game's rank. The joint encoder predicts crashes within 16 and 32 frames for each steering choice. The per-rival version also predicts risk within 48 frames. It combines the rider's own risk with a shared estimate for each visible rival. Rivals can change order without changing their combined risk.

The network trains for 160 epochs, with four complete passes over simulated decisions. It finishes with 128 updates on verified firsts from standard starts and uninterrupted play. The comparison uses the same first-place labels and update count with branch losses and the risk penalty disabled.

## Recovery

`make bike-recovery` freezes the first policy. It drives 392 practice races on A4, A5 and all five B tracks. Each race includes three four-frame steering mistakes. The final starts after a verified qualifying Challenge so the student also gets to practice finals it would have missed.

MCTS searches every twentieth decision outside crashes with a random starting offset, plus up to four positions before each crash. All rollouts from those positions enter training. The student supplies no moves to copy, even when it finishes first.

The first nine simulations from each root try each steering choice once, then use neutral steering. Where one choice avoids a crash for 32 frames or reaches the line and another crashes, the policy learns to put less probability on the unsafe choices. This includes examples from races that finished below first.

The recovery run trains a new network from the same seed on the combined data. It writes the actor hash, student races, checkpoint and plots under `BIKE_RUN/recovery`. Select that checkpoint with `BIKE_MODEL` for verification and evaluation.

## Evaluation

`policy.pt` reads current RAM, predicts throttle and lowers the scores of risky steering choices. The value and outcome heads are training-only. The greedy player uses no emulator snapshots, future frames, saved route or fallback policy.

`evaluation/results.json` counts firsts per course, final races reached and starts won in both races. Each suite treats an unreached final as a missed win. The tilt suites replace four frames once in the specified race. `campaigns.json` records uninterrupted ranks. The player gets no retries.

`make bike-confirm` freezes the checkpoint and uses 20 additional start delays and 10 additional mistake positions per race. It writes the same metrics to `confirmation/`.

`training.json` counts the simulations and decisions. `rewards.png` plots first-place rates during training. `timing.json` records actual emulator calls including replay, CPU time, wall time and the first ten million frames.
