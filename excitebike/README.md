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
make bike-selfplay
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

## Continued self-play

`make bike-selfplay` runs ten rounds of ten million live race frames. Training needs the recovery run's `policy.pt` and `prediction.pt`. If an older run saved only the policy, rerun recovery in a fresh directory using the same teacher data and seed. The greedy player still needs only `policy.pt`.

Every 16 frames MCTS tries all nine steering inputs with matched neutral continuations. Seven more simulations use the policy prior, exploration noise and alternative follow-up moves. Each simulation restores FCEUmm snapshots, looks ahead up to 48 frames and uses the learned value for live leaves. A finish uses the NES results screen. The value head trains against observed outcomes and progress.

The [native search](../vendor/fceumm-env/src/bike/tree.h) chooses and backs up moves. [Simulation](../vendor/fceumm-env/src/bike/simulation.h) advances the console. The [ledger](../vendor/fceumm-env/src/bike/ledger.h) records all 16 visits. Python supplies the policy, value estimates and random draws. Training and search share the same observation encoder and scoring rules.

Within a race, the search reuses four-frame transitions only when the complete serialized FCEUmm state and controller inputs match. If a complete 16-frame action matched and stayed clean without reaching the finish, the live console can resume its exact final snapshot. Other actions run frame by frame. A separate rendered replay still checks every decision against live RAM. Each tree node keeps its own visits, score and clean history. Reusing an exact transition saves emulator calls without removing any branch targets.

The rider sometimes tries a close alternative or takes a four-frame tilt. Both are excluded from imitation. All visits still train value, outcomes and crash risk. Only first-place races supply imitation targets. The policy and value head continue from the previous round. Each update also rehearses original teacher moves.

By default the coordinator reuses its local `WORKERS` pool to audit races and prepare targets. It preserves filename order and balances outcomes across the whole round. On Linux, allow space in `/dev/shm` for the CPU tensors (about 6.6 GB for the measured 10M-frame round). If a worker's share is too small, the coordinator rebuilds the targets locally.

The training Make targets disable NumPy's huge-page requests to avoid memory compaction stalls. Set `NUMPY_MADVISE_HUGEPAGE=1` to opt back in.

On CUDA, self-play training warms up with real updates, then replays one graph per batch shape. This keeps every sample in uneven batches. CPU runs and short rounds use the same losses without graph capture.

An extra input identifies the current track from RAM. It distinguishes identical openings that need different lane changes. Its embedding starts at zero so the first collection uses the original scores.

A first earns 1. A clean first earns 1.25. A crash, overheat or an abrupt speed drop of at least 0.25 pixels per frame costs the clean bonus. The check runs every NES frame. Normal jump drag and throttle changes stay below the threshold in the standard demonstrations.

Only live race frames count toward the budget. Search, menus, result screens, rendered replay and evaluation only affect the emulator totals. Each of 32 streams stops at its exact quota. A partial race keeps its branch evidence and contributes no placing. The schedule covers all ten courses with extra starts on B3–B5.

From round two, 30 starts per round use zero delay with no random override or forced tilt. A route can replace a rehearsal example only if the entire pair or uninterrupted campaign took first. Prefer more clean wins, then fewer crashes or overheats, then fewer abrupt speed drops. Reject conflicting labels at identical observations.

`selfplay-100M/selfplay.png` plots search-assisted rewards. `rewards.png` tracks greedy validation on 200 starts. `round-*/by-track.csv` records repeated firsts. A separate 400-case confirmation checks the initial, selected and last policies. In pipeline mode the initial check overlaps remote collection. Rerunning the same command resumes completed episodes and rounds.

## Timing a single machine

Point `BIKE_MODEL` at a directory containing `policy.pt` and `prediction.pt`. This runs one fresh 10M-frame collection with the same exploration, MCTS, value head, branch recording and rendered replay as a first round. It keeps both networks fixed.

```sh
make bike-benchmark BIKE_MODEL=build/excitebike/recovery BIKE_BENCH=build/bench-01 \
    BIKE_PGO=1 NROM_JIT=1 WORKERS=16 BIKE_ARGS="--frames 10000000 --seed 10001"
```

Choose a new `BIKE_BENCH` for each trial. The timer includes collector startup, saving and worker shutdown. Compilation, the independent audit and plotting happen outside the timer. `throughput.json` reports live frames per wall second and a SHA-256 over all race and branch archives in race order. `selfplay.png` plots rewards and firsts when races finish. The round directory holds the raw data and `by-track.csv`.

On x86-64 Linux and both Intel and Apple Silicon Macs, `NROM_JIT=1` enables the optional FCEUmm recompiler for supported NROM cartridges. Other mappers keep the interpreter. Omit both build switches for a portable build. The search uses private in-memory snapshots between frames. Rendered checks skip only the final RGB copy to the display buffer.

On Apple Silicon, use native arm64 Python and the Xcode command line tools with `xcrun llvm-profdata`. Set `WORKERS` to the Mac’s CPU count or omit it. Keep the same host and math backend when comparing trace hashes. Small differences in value predictions can break search ties across machines.

With `MKL_CBWR=COMPATIBLE`, MKL workers on one host share the round's weights through a temporary memory map. Each worker owns its emulator, search cache and model scratch space. On AVX-512 builds, each worker checks single-row matrix products against PyTorch before enabling the packed kernel. Other backends keep ordinary PyTorch inference. The benchmark sets the MKL mode before launching the collector.

## Joining a training run

Use an encrypted private network such as Tailscale. The coordinator and workers need the same checkout, dependencies, native build and local ROM. Only the coordinator needs the teacher data and recovery weights. Generate a key once and securely copy it to the same path on each participating machine.

```sh
umask 077
mkdir -p ~/.config/mariorl
python3 -c 'from pathlib import Path; import secrets; (Path.home()/".config/mariorl/cluster.key").open("x").write(secrets.token_hex(32))'
```

On the training machine, use its private IPv4 address. It joins its own queue and runs the learner.

```sh
make bike-selfplay BIKE_HOST="$(tailscale ip -4)" BIKE_PLAY=build/pair BIKE_ARGS="--frames 10000000"
```

To overlap a 10M-frame round with training, add `--pipeline-episodes 64` to `BIKE_ARGS`. Workers keep the starting policy and value head for the whole round. The learner audits completed episodes and trains on every simulated decision twice, including losses and cutoffs. It balances outcomes within each group. This changes update order and weighting. The last group keeps a winner for imitation. `order.json` records the episode order for replay and `pipeline.json` records elapsed seconds for each stage.

The default search uses 16 visits with 48 frames of lookahead. This faster option keeps all 16 visits, uses 32 frames for most races and restores 48 for the A5, B3 and B5 finals.

```sh
make bike-selfplay BIKE_HOST="$(tailscale ip -4)" BIKE_PLAY=build/mixed BIKE_PGO=1 NROM_JIT=1 \
  BIKE_ARGS="--frames 10000000 --pipeline-episodes 64 --search-depth 2 --deep-finals A5 B3 B5"
```

On each extra machine, join at any time. Set `WORKERS` to limit the number of local processes. The default uses all cores.

```sh
make bike-join BIKE_HOST=tinytim BIKE_PGO=1 NROM_JIT=1
```

With GCC on Linux or Apple Clang on macOS, add `BIKE_PGO=1` to either training or joining. The first launch profiles FCEUmm on all ten courses, recompiles the core and checks the search outputs. It stores the optimized extension in `BUILD/bike-pgo`. Run `make bike-pgo` ahead of time to exclude compilation from startup.

Check throughput from any checkout with Python 3 and the key.

```sh
make bike-status BIKE_HOST=tinytim
```

Workers pull new weights each round and return compressed race and branch files. The worker pool uses `MKL_CBWR=COMPATIBLE` so small differences in CPU math on Intel and AMD do not break ties differently. An unresponsive worker's assignments return to the queue after 60 seconds. Late results cannot count twice. No SSH, rank list, shared filesystem or Ray service is needed during training. Pass `--port` or `--key-file` in `BIKE_ARGS` to override port 27462 or the key path.

The coordinator writes `throughput.jsonl` during collection and `distributed.json` after the last upload. Live frames per second use completed uploads and one wall clock across hosts. Emulator frames include search, menus and rendered replay. Timing starts at the first worker registration and includes checkpoint downloads. For end-to-end live FPS, divide the live budget by the wall time of the entire training command. In pipeline mode collection overlaps other stages, so adding their timings would count some work twice. Use the same command to resume completed rounds. An interrupted distributed round can be finished locally by omitting `BIKE_HOST` and setting `MKL_CBWR=COMPATIBLE`.

## Replaying crash alternatives

`make bike-rehearse BIKE_ROUND=10 BIKE_ARGS=--control` repeats the last standard-start practice from `before-standard.pt`. It reads the original demonstrations, recovery races and verified self-play rounds through the requested round. The main run stays unchanged.

Each replay example has at least one steering choice that crashed within 16 frames and one that survived. Rehearsal discourages the crashing choices only when the throttle matches. A collision after the next decision might still be avoidable.

The policy and greedy validation go to `rehearsal-10/`. The optional `control/` repeats the same number of updates from the same weights using standard starts alone. No additional self-play frames are collected.

## Evaluation

`policy.pt` reads current RAM, predicts throttle and lowers the scores of risky steering choices. The value head also guides search during training. The greedy player uses no emulator snapshots, future frames, saved route or fallback policy.

`evaluation/results.json` counts firsts per course, final races reached and starts won in both races. Each suite treats an unreached final as a missed win. The tilt suites replace four frames once in the specified race. `campaigns.json` records uninterrupted ranks. The player gets no retries.

`make bike-confirm` freezes the checkpoint and uses 20 additional start delays and 10 additional mistake positions per race. It writes the same metrics to `confirmation/`.

`training.json` counts the simulations and decisions. `rewards.png` plots first-place rates during training. `timing.json` records actual emulator calls including replay, CPU time, wall time and the first ten million frames.
