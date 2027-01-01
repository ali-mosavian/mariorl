# MarioRL

Train one network to play all 32 Super Mario Bros. levels. Only training uses search. At play time the network chooses one of eight button combinations every four NES frames.

The [Excitebike experiment](excitebike/README.md) uses the same emulator and counts only first place.

The [Super Mario Bros. 3 experiment](smb3/README.md) learns World 1 from power-on search and distributed self-play.

The [Punch-Out!! experiment](punchout/README.md) trains a single policy on all 14 bouts.

## Run

Use Linux with Git, Make, GCC, G++, uv and a local copy of the NES ROM. The measured setup uses CUDA for training and one CPU worker per hardware thread for FCEUmm. The fork is pinned by the submodule. No saved routes or weights are required.

```sh
git submodule update --init
export MARIO_ROM=/absolute/path/to/super-mario-bros.nes
make setup
make test
make train
make verify
```

The ROM must have SHA-256 `ec299b990e8bfee8ba46e3f61d63b2e1ae5b8a2e431de84e2e4bbd692dc53586`.

Each training run needs a new directory. The default is `build/policy`. Pass the same `RUN=build/another` to each command for another run. Set `WORKERS` to override the CPU count. `make evaluate` repeats the rendered tests on the saved network.

To use the value head during self-play and test recovery, run

```sh
make train RUN=build/value MCTS_LEAF=value
make verify RUN=build/value
make recovery RUN=build/value
```

The default `MCTS_LEAF=progress` keeps the original training recipe. Both modes use the same search budget and proposals. To compare the players, also run `make recovery` on the original run.

## Native search

Mario, Mario 3 and Excitebike share the [C++ tree operations](vendor/fceumm-env/src/search/tree.h). C++ selects branches, advances the emulator and backs up scores. Python supplies the game-specific training data, model predictions and random draws.

The native build enables the [FCEUmm](vendor/libretro-fceumm) CPU JIT on x86-64 and arm64 Linux and macOS. Its dispatcher runs a frame at a time and calls C at device and timing boundaries. Incompatible mappings and CPU hooks use the interpreter. Use `make native CPU_JIT=0` for an interpreter build.

Live frames count the controls accepted for gameplay. Emulator frames count every step actually run, including search and rendered verification. Compare the same counter over the same workload.

## Training

1. Search from emulator snapshots with random button sequences. The longer searches use seeded, level-specific progress hints for pipes, water and mazes. Play the winning inputs back in FCEUmm and check the next stage or the final victory sequence.
2. Train on each full path from the search root to its leaf, including revisits and unsuccessful searches. Each simulation carries equal weight within its outcome. Wins, deaths, stalls and cutoffs each get a quarter of the outcome loss. Only actual terminal outcomes train action values over the last 30 decisions. Only verified wins supply actions to imitate.
3. Pretrain on four timing phases, varied starts and two continuous games. Play 160 starts with the network guiding MCTS. Each search tries one policy proposal and six randomized alternatives across 16 simulations. A separate comparison at 1-2 delays 312 through 315 tests every first button with the same continuation.
4. Update the same network on search outcomes alongside verified wins. Keep new observations from self-play even when a winning route takes a different turn. For repeated observations, keep the first verified action, giving the campaigns and practice routes priority. The training-only outcome head is discarded.

With `MCTS_LEAF=value`, each live rollout ends with an evaluation of the leaf RAM and previous button. MCTS removes position shaping, discounts back to the root and backs up the score. The dueling value head estimates the mean action score. It is not a win probability. A confirmed finish scores +1 and a terminal loss scores −1. A safe policy preview still takes priority during waits and movement. The initial search and fallback repairs use their original heuristics.

The first decision uses course, inventory, vertical speed and whether an active object is within one tile horizontally. Later decisions use player, object, terrain and motion data, the interval timer, the game clock and the previous button combination. There is no action table, second policy or emulator lookahead at inference.

## Results

- `policy.pt` is the player. `pretrained.pt` is its earlier checkpoint.
- `timing.json` measures wall time from the start of the training process. It counts calls to FCEUmm including reset, search, replay, probes and rendered tests. Restoring a snapshot never subtracts frames.
- `rewards.png` and `rewards.json` track greedy play at delays 0, 1, 12 and 30. Returns exclude unfinished trials.
- `trees/` and `feedback/` store shared paths, buttons, RAM changes and outcomes. `initial-search.json` and `feedback-search.json` record collection, loss weights and samples per pass. `selfplay.json` compares guided and greedy starts.
- `evaluation/summary.json` counts wins per level at every integer start delay from 0 to 315, including training timings. `evaluation/campaigns.json` covers two uninterrupted one-life games from power-on. These checks vary start timing.
- `make recovery` plays the 320 fixed trials in `tests/mistakes.csv` with full rendering and no search. It overrides one zero-based decision for up to four frames. The policy sees the button Mario actually received. `recovery/summary.json` counts level clears after changed inputs and reports unchanged or unreached inputs separately. `recovery/starts.json` records every action and result.
