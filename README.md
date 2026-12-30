# MarioRL

Train one network to play all 32 Super Mario Bros. levels. Only training uses search. At play time the network chooses one of eight button combinations every four NES frames.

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

## Training

1. Search from emulator snapshots with random button sequences. The longer searches use seeded, level-specific progress hints for pipes, water and mazes. Play the winning inputs back in FCEUmm and check the next stage or the final victory sequence.
2. Train on each full path from the search root to its leaf, including revisits and unsuccessful searches. Each simulation carries equal weight within its outcome. Wins, deaths, stalls and cutoffs each get a quarter of the outcome loss. Only actual terminal outcomes train action values over the last 30 decisions. Only verified wins supply actions to imitate.
3. Pretrain on four timing phases, varied starts and two continuous games. Play 160 starts with the network guiding MCTS. Each search tries one policy proposal and six randomized alternatives across 16 simulations. A separate comparison at 1-2 delays 312 through 315 tests every first button with the same continuation.
4. Update the same network on search outcomes alongside verified wins. Keep new observations from self-play even when a winning route takes a different turn. For repeated observations, keep the first verified action, giving the campaigns and practice routes priority. The training-only outcome head is discarded.

The first decision uses course, inventory, vertical speed and whether an active object is within one tile horizontally. Later decisions use player, object, terrain and motion data, the interval timer, the game clock and the previous button combination. There is no action table, second policy or emulator lookahead at inference.

## Results

- `policy.pt` is the player. `pretrained.pt` is its earlier checkpoint.
- `timing.json` measures wall time from the start of the training process. It counts calls to FCEUmm including reset, search, replay, probes and rendered tests. Restoring a snapshot never subtracts frames.
- `rewards.png` and `rewards.json` track greedy play at delays 0, 1, 12 and 30. Returns exclude unfinished trials.
- `trees/` and `feedback/` store shared paths, buttons, RAM changes and outcomes. `initial-search.json` and `feedback-search.json` record collection, loss weights and samples per pass. `selfplay.json` compares guided and greedy starts.
- `evaluation/summary.json` counts wins per level at every integer start delay from 0 to 315, including training timings. `evaluation/campaigns.json` covers two uninterrupted one-life games from power-on. These deterministic checks do not measure recovery from unexpected input.
