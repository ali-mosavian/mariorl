# Training for level completion

The policy takes game RAM and the previous 64 controls. Each decision lasts up to four NES frames. Down enters vertical pipes in 8-4. New policies keep coins and lives but ignore the timer-dependent score. Older weights select their original inputs by shape.

Training verifies each success from the start and fits the dueling Q-network to discounted returns and winning actions. Greedy evaluation supplies no step index, delay, saved state or recorded actions.

## Build FCEUmm

MarioRL pins [alim/headless-multi-instance](https://github.com/ali-mosavian/libretro-fceumm/tree/alim/headless-multi-instance) in the `vendor/libretro-fceumm` submodule. The build initializes it on first use and compiles the recorded commit in a fresh directory. It needs Git, Make, a C/C++17 toolchain and Python 3.12. The MarioRL wrapper in `vendor/fceumm-env` disables audio mixing and enables link-time optimization on Linux.

```bash
uv sync --extra native --extra plot --extra dev
PY=.venv/bin/python
FAST=$(PYTHON="$PY" patches/cpu/build-fceumm.sh)
export PYTHONPATH="$FAST:."
"$PY" -m pytest -q patches/cpu/check.py -k 'headless or fceumm'
```

Use the path the build prints. The first build also creates `build/fceumm-headless`. Rebuilding leaves this link alone so workers joining a running job load the same extension. The build records the core commit in `$FAST/../../revision`.

To adopt a newer commit from the fork, run `git submodule update --init --remote -- vendor/libretro-fceumm`, review and stage the updated submodule, then rebuild and test before committing the new pin.

## Reward plots

`train_self_imitation.py --output runs/policy.pt` writes `runs/policy.rewards.png`, a CSV of the plotted means and a JSONL record of every attempt. One CPU worker plays a frozen copy of the network before training, every 25 epochs and at the final epoch, including early stops. The plot follows the current weights at each sample. The saved checkpoint can come from an earlier epoch.

The default probes are 1-1, 2-2, 4-4 and 8-4 at zero delay. Use `--reward-every 10 --reward-levels 1-1 2-2 --reward-delays 0 1 4 12 30` for ten attempts per sample. Keep reserved starts out of this list. More probes use more CPU. Three pending evaluations can pause the optimizer until one finishes. Use `--reward-every 0` to skip them.

The top curve shows discounted return from the first controlled decision. A death from spawn earns −1. A longer win earns less than a short win. The bottom curve counts clears independently. Search cutoffs and deaths before control count as unsuccessful attempts with no return. The CSV lists both `scored` and `attempts`.

MCTS self-play writes `rewards.png` and `rewards.csv` in the output directory. Each point covers one complete set of levels for a delay and trial. The policy stays frozen while collecting these games.

Both PPO scripts and distributed training write the same filenames. They plot the mean **undiscounted** episode reward for new lives since the previous reading, excluding snapshot retries. The CSV updates at each reading. The image refreshes at most every 30 seconds and on shutdown. The first point appears when a life ends. Headless rendering uses Matplotlib from the project's `plot` extra.

## MCTS and self-play

```text
MCTS on NES copies -> verified wins -> train the first policy
                                               |
                                               v
                  live NES -> RAM + controls -> policy
                     ^                          |
                     |                   preview in a copy
                     |                     /          \
                     |                  safe        death or stall
                     |                    |             |
                     +---- play move <----+------- guided MCTS
                              |
                       completed games
                              |
              wins + MCTS votes -> update the policy -> play again
```

Only the planning copy rewinds. Each decision holds one input for four frames. The usual preview covers 30 decisions. A longer check lets the policy finish a deliberate wait or back up for a jump. A search uses 16 simulations over seven proposals, including the policy's own continuation.

The original single-round script keeps root visits, live controls and verified winning returns. The continuous loop below also saves every search branch.

## Continuous self-play on Omen

```text
verified MCTS routes -> pretrained policy
                              |
       +----------------------v----------------------+
       | play all 32 levels, vary one four-frame move |
       +----------------------+----------------------+
                              |
                 save state and try 8 moves
                 then expand the search tree
                              |
           +------------------+-----------------+
           |                                    |
    verified winning moves             matched outcomes
           |                                    |
           v                                    v
     policy update                 policy + finish + death risk
           |                                    |
           +------------> play without search <-+
                                  |
                 best validated policy plays the next round
```

The original network stays frozen. A small network learns when to keep its move and when to change it. It sees player and object RAM, the clock, previous buttons and the original policy scores. Greedy play needs only the checkpoint.

At each search root, every control gets one rollout with the same continuation policy and budget. These eight outcomes train the second model to predict completion and death within 96 frames for each button. Short cutoffs and stalls supply no finish target. Later MCTS visits can supply winning moves. Both models learn the same verified controls after the perturbation, never the injected move or moves from lost games.

The two models use the same minibatches and updates. Only the second learns the two extra predictions. Its estimates also guide MCTS when it plays. Each model starts the next update from its own weights.

Each round uses 12 new starts per level and 16 simulations per search, with up to two searches per life. Training compares search with a separate greedy run. A stall in a short preview can be a deliberate wait.

The selection test uses eight fixed interventions per level. Promotion requires more clears than the incumbent, all 32 standard starts and a one-life game from the title. Ties keep the incumbent. The benchmark schedules stay outside this loop.

New runs use the [pinned FCEUmm build](#build-fceumm). It omits unobserved background pixels on NROM with CHR ROM. Every scanline still runs. Sprite-zero candidates use the actual background. Mapper IRQs, PPU callbacks and scanline observers keep full rendering. The wrapper discards sound, so it leaves DMA and interrupt timing active with mixing disabled.

Use the original `$R/runtime` to resume an old run or verify old snapshot hashes. Muting changes serialized audio state. The new core can load those saves, but regenerating them from reset produces different bytes. The archived runs are `self-play-20261229a`, `self-play-motion-20261229a` and `self-play-long-20261229a` under `checkpoints/`.

```bash
R=checkpoints/level-clears-20261228a
P=$R/mcts/refined/ram.pt
OUT=checkpoints/self-play-headless
PY=${PY:-.venv/bin/python}
FAST=${FAST:-$(PYTHON="$PY" patches/cpu/build-fceumm.sh)}
export PYTHONPATH="$FAST:." OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 15 "$PY" -m scripts.recovery_self_play "$P" "$OUT" --schedules "$R/measurements" --rounds 6 --workers 6
nice -n 15 "$PY" -m scripts.evaluate_recovery "$P" "$OUT" 6 --guided --workers 6
```

Raise `--rounds` to resume. Zero keeps playing until interrupted. Use a fresh directory for a different checkpoint or configuration. `latest.json` identifies the winner. `rounds.csv` records the actor, paired search results, CPU seconds and development clears.

`selected.rewards.png`, `policy.rewards.png` and `risk.rewards.png` track fixed development trials. The other two plots track the changing exploration games. Each plot has a CSV. Every evaluation writes per-level counts.

`audit-006/greedy.csv` reports repeated clears, actual button changes and recovery from identical prefixes. `guided.json` compares the same post-error snapshots at equal simulation budgets. Its CPU time covers search and excludes replaying the opening and verifying the selected controls.

### Checking the probability estimates

Run `"$PY" -m scripts.calibrate_recovery "$OUT" 6` after training. Each checkpoint predicts the outcomes of the next round's eight matched alternatives. The script fits a separate scale and intercept for finish and death, ignoring unknown outcomes. For each round from three onward, it scores the adjustment fitted to earlier rounds only.

`round-006/risk/calibration.json` records the mean squared probability errors. Lower is better. The script writes `calibrated.pt` alongside the original weights. This changes the search priors and preserves the greedy controls.

### Optional motion search

The second experiment uses `P=$R/mcts/steady/ram.pt`, `OUT=checkpoints/self-play-motion-headless` and adds `--forecast` to both commands.

The actor first plays the clean start in a copy. If the eight matched actions fail after exploration, MCTS can try the actor's planned continuation. It can also search for a short sequence that recovers Mario's position and velocity. After a wait, it checks acceleration by measuring how far the two copies drift once Mario starts running.

The 16 rollouts include these proposals. Generating them takes extra work. In `rounds.csv` add `forecast_cpu` to `guided_cpu` for the total. `motion_probes` counts short action probes in the motion search. The separate `motion-search.json` test includes the extra work in its CPU total. Greedy evaluation uses no forecasts.

### Longer self-play with mistakes during movement

Use `--moving-after 6` with `--forecast` to change the mix after six completed rounds. Keep the same switch point when resuming.

```bash
LONG=checkpoints/self-play-long-headless
P=$R/mcts/steady/ram.pt
nice -n 15 "$PY" -m scripts.recovery_self_play "$P" "$LONG" --schedules "$R/measurements" \
  --rounds 24 --forecast --moving-after 6 --workers 6
```

For nine of twelve attempts on each level, choose a decision during movement from the current policy's clean rollout. Mario must have reached x=96 and be at least 24 inputs away from the end. Use the first shuffled alternative that changes motion or ends the game. Keep immediate deaths. If there is no suitable decision, the original intervention stays in the batch.

The planner saves the last pre-input state. If simpler proposals fail, it can search for short sequences that bring Mario's position and velocity back to his predicted path. This proposal counts toward the 16 rollouts. Its short action probes are recorded separately.

The two models rehearse twelve more delayed training starts per level. After the switch, each candidate faces the original 256 development games and 256 moving mistakes. Promotion requires a higher combined score, at least as many moving recoveries, all 256 unperturbed development clears and both standard checks. The moving plots start at the switch. `rounds.csv` includes the number of targeted attempts and the CPU cost of sampling them.

To compare the three planners on identical changed inputs, run both commands after selection.

```bash
nice -n 19 "$PY" -m scripts.evaluate_recovery "$P" "$LONG" 24 --workers 6 --guided --forecast
nice -n 19 "$PY" -m scripts.evaluate_recovery "$P" "$LONG" 24 --workers 6 --tracking
```

`guided.json` measures MCTS alone. `motion-search.json` adds short motion repairs. `tracking-search.json` also saves the state just before the mistake and follows the policy's predicted motion when the short repairs fail. Each audit charges the forecast and probes to CPU time separately from the fixed count of 16 tree rollouts.

### Learning command corrections

The controller remembers the buttons the policy requested. After each decision it compares the previous request with the input the emulator received. This requires controller feedback. It sees neither the intervention schedule nor the starting delay.

The first round of motion search supplies successful corrections. The trainer tries short sequences from the same training states and learns offsets for the network's player observations until Mario rejoins his expected motion. A second pass tries changes to the first twelve moves after takeoff. The resulting table is specific to the teacher, level and wrong button. It never writes to the console's RAM.

To reproduce the controller experiment from the archived motion run, use its runtime.

```bash
OUT=checkpoints/self-play-motion-20261229a
P=$R/mcts/steady/ram.pt
MEM=checkpoints/self-play-memory-20261229a
export PYTHONPATH="$R/runtime:."
nice -n 15 "$PY" -m scripts.learn_command_memory "$OUT" "$MEM" --workers 4
nice -n 15 "$PY" -m scripts.evaluate_command_memory "$P" "$OUT" "$MEM/evaluation" \
  "$MEM/predictor.json" "$MEM/predictor2.json" --workers 4 --audit
```

`evaluation/memory.rewards.png` includes the parent, remembered buttons alone and both fits. `evaluation/selection.json` freezes the best development result before testing it. The learned sequences apply only during the initial wait. After departure the controller still remembers the intended buttons. Neither mode runs MCTS at inference.

### Planning after a changed input

The online planner takes the last two emulator snapshots and the actual controls so far. It first simulates the memory controller. On failure it tries the eight alternative continuations with the self-play policy. It can then predict a clean trajectory from the earlier snapshot, search for short repairs and track progress relative to that trajectory. The live game only advances.

The paired audit reconstructs the exact prefix from the teacher's recorded controls. It checks the first simulation against the independently played memory controller, then replays the chosen moves with rendering. The planner sees neither reference result.

```bash
ACTOR=$("$PY" -c 'from pathlib import Path
import sys, json
from scripts.recovery_self_play import active
p, out = map(Path, sys.argv[1:])
print(active(p, out, json.loads((out / "latest.json").read_text())["selected"]))' "$P" "$OUT")
nice -n 15 "$PY" -m scripts.evaluate_response_search "$P" "$ACTOR" "$MEM/predictor2.json" \
  "$OUT/baseline/forced.json" "$MEM/evaluation/predictor2/forced.json" "$MEM/search" --workers 4
```

The planner stops at a verified win. Its limit of 16 simulations includes the first simulation and the optional forecast. Short motion probes cost extra. `search/results.json` reports CPU seconds including these probes and the cost of saving the previous state. `search/games.csv` records each start separately.

To play from reset without a reference trajectory, use the same parent, actor and learned response table. The first command changes the jump on decision 138 of 1-1 to Right. Omit `--change` for an untouched game. The second runs the fixed schedule.

```bash
"$PY" -m scripts.play_recovery "$P" "$ACTOR" "$MEM/predictor2.json" runs/midair \
  --level 1-1 --delay 219 --change 138 1
"$PY" -m scripts.play_recovery "$P" "$ACTOR" "$MEM/predictor2.json" runs/moving \
  --schedule "$OUT/challenge/changes.json" --seed 202612291 --workers 4
```

The agent keeps the previous emulator state before each command. A mismatch between requested and delivered buttons triggers planning. This test permits one changed input per game. Its CPU total includes playing the whole level and saving those snapshots.

### Predicting the next controls

The moving controller compares the requested button with the one the console received. If they differ, a neural network predicts the next 64 intended inputs from the previous observation. A second network can change the first predicted move or return control to the base policy. These controllers never call the emulator to plan.

```bash
MOVE=checkpoints/self-play-moving-20261229a
HORIZON=checkpoints/self-play-horizon-20261229a
MEM=checkpoints/self-play-memory-20261229a
nice -n 19 "$PY" -m scripts.evaluate_moving_feedback "$R/mcts/steady/ram.pt" \
  "$MOVE/fresh/tasks.json" runs/moving-policy "$MOVE"/final/*.pt "$HORIZON/final/horizon.pt" \
  --memory "$MEM/predictor2.json" --workers 4
```

`forecast.pt` uses the predicted inputs unchanged. `policy.pt` imitates winning choices. `risk.pt` adds training targets for completion and death. `value.pt` also uses those estimates to choose its next action.

`horizon.pt` predicts up to 256 inputs. Its stop symbol returns control to the pretrained policy immediately. The emulator receives only actual buttons.

### Playing from the title screen

The timed policy observes seven random-generator bytes to decide when to start moving in 1-1 and 1-3. It uses a retrained action layer from 1-4 onward. A title wait delays the Start button before the first game. A level delay waits after control begins.

```bash
TITLE=checkpoints/self-play-campaign-20261229a
nice -n 15 "$PY" -m scripts.evaluate_timed_campaign "$R/mcts/steady/ram.pt" "$TITLE" \
  runs/titles --title-waits 0 1 4 12 30 --workers 2
```

Use `"$TITLE/phase-aware"` as the second argument and a new output directory to test the later opening rules. They also count how many idle inputs Mario has made in 1-3. If the title demo ignores Start, `games.csv` records a failed attempt with `started=0`. It contributes no level attempts.

## Reproduce the Omen run

Use Python 3.12 with the repository dependencies and the `mario_single_env` extension from Omen's FCEUmm fork. The run directory contains a platform-specific build on each machine. The ROM comes from the installed gym package.

The archived runs used `65416b7` with mixing enabled. Use the archived runtime for byte-identical snapshots. For new training, use the [pinned build](#build-fceumm).

```bash
R=checkpoints/level-clears-20261228a
PY=.venv/bin/python
# On Omen
test ! -x build/flags-20261228a/env/bin/python || PY=build/flags-20261228a/env/bin/python
export PYTHONPATH="$R/runtime:."
M=$R/mcts
C=$M/steady
"$PY" scripts/evaluate_levels.py "$C/ram.pt" --campaign --render --output "$C/check-game.json"
"$PY" scripts/evaluate_levels.py "$C/ram.pt" --render --delays 17 20 23 26 29 {33..127} \
  --batch-size 50 --workers 4 --output "$C/check-unseen.json"
"$PY" scripts/evaluate_levels.py "$C/ram.pt" --campaign --render --delays 17 20 23 26 29 {33..127} \
  --batch-size 25 --workers 4 --output "$C/check-games.json"
```

`steady` is the updated clock model. For the checkpoint selected by the validation rule, use `C=$M/refined`. Both models use the same parent and self-play data. See `$M/selection.json` and `$M/timer-pair.json` for the frozen selection and test sets.

`--campaign` presses Start on the title screen, plays every stage in order, and stops on the first death. Without it, each level starts independently. A clear requires the next stage or the end of the victory sequence in 8-4.

## Count repeated clears

The second command uses Bash or Zsh brace expansion for 100 distinct initial idle times per level, in NES frames. For just one level add `--levels 8-3`. Repeating a fixed start with the same greedy policy produces the same trajectory.

The third command delays only the first playable frame of 1-1. Later stages inherit the previous stage’s state. Each stage’s denominator is the number of lives that reached it. The JSON identifies each game by `campaign_delay`. Use `--title-wait 36` to press Start 36 frames later or `--device cuda` for GPU inference.

Each evaluation writes one JSON record per attempt and a sibling `.levels.csv` with clears, attempts, clear percentage and distinct winning button sequences. The CSV updates after each level or campaign batch. Use separate output names for different checkpoints or test sets.

`controls_sha256` hashes one controller byte per policy decision. It excludes the delay and automatic transitions. `nonidle_sha256` also excludes decisions with no buttons pressed. Distinct sequences can still follow the same route.

The JSON records the delay, final position and finish reason. In runs with `transition_seconds`, both `seconds` and `emulator_seconds` include entry, idle frames and level endings. Subtract `transition_seconds` from both to measure time under player control, the only interval timed by earlier runs. Parallel runs sum worker time.

The split is in `measurements/delays.json`. Results on held-out delays measure sensitivity to timing on familiar levels. A clear after an early pause can use exactly the same route as a demonstration.

The run directory also includes the fixed four-frame intervention schedule. Each pair starts in a fresh emulator. After the scheduled input, one game continues greedily. The other previews its moves and calls MCTS when it predicts trouble.

```bash
mkdir -p build
test_run=$(mktemp -d "$PWD/build/recovery.XXXXXX")
"$PY" "$R/measurements/recovery_probe.py" "$C/ram.pt" "$test_run/forced" 3 greedy
"$PY" "$R/measurements/recovery_probe.py" "$C/ram.pt" "$test_run/forced-assisted" 3 mcts
```

In the resulting CSV, `changed` counts interventions that actually replaced an intended button. Use `wins_when_changed` for the numerator. The raw JSON also records the intended button, submitted actions, simulations and CPU time per attempt.

## Run a self-play round

The initial 32 trajectories use 21 unguided search wins and 11 additional UCT solutions. The offline teacher uses progress hints for underground exits, castle passages and the pipes in 8-4. The source and control hashes are in `mcts/teacher/sources.csv`.

```bash
mkdir -p runs
"$PY" scripts/train_self_imitation.py "$M/teacher/episodes" --workers 3 --output runs/seed.pt
"$PY" -m scripts.mcts_self_play runs/seed.pt --delays 0 1 4 12 30 --seed 314 --cap 1100 \
  --workers 3 --output runs/play
"$PY" scripts/train_self_imitation.py "$M/teacher/episodes" --init runs/seed.pt \
  --self-play runs/play --lr 0.00025 --epochs 180 --workers 3 --output runs/after.pt
"$PY" scripts/evaluate_levels.py runs/after.pt --render --delays 0 1 4 12 30 \
  --workers 3 --output runs/after.json
```

Use the exact checkpoint that played the games for `--init`. For another round, play with `runs/after.pt`, retain the old successful episodes as input data, and pass the new games to `--self-play`. Use a separate output directory per round. Append `--trials 5` to self-play to repeat each start with five search seeds.

To collect more teacher paths, use `"$PY" -m scripts.mcts_teacher --levels 1-1 1-2 --output runs/teacher`. Add `--prior "$M/teacher/episodes"` to try an earlier route first. For a continuous game use `--campaign` without `--levels`. The teacher reports zero simulations when a prior already works. The live self-play agent never reads a prior route.

The varied-start runs add timed waits and jumps triggered by approaching enemies to the demonstrations. The network chooses every input during evaluation.

With `--countdown`, the policy sees the timer once Mario has chosen to wait and no button presses remain in the history. Earlier checkpoints required 64 idle decisions. At a 359-frame start delay, that hid the signal to leave 2-2 until 16 frames too late. Loading an old checkpoint preserves its original inputs. Training a new countdown policy, including an update, uses the corrected timing.

## Reproduce the timed MCTS policies

The two campaign directories contain 32 successive stages each. `phased/demos` contains 410 independent starts. `robust/demos` expands the five levels where enemies reach Mario early, for 756 starts. The full list of sources is in `robust/sources.csv`.

```bash
mkdir -p build
run=$(mktemp -d "$PWD/build/mario.XXXXXX")
games=("$M/clock-games/d0" "$M/clock-games/d1")
fit=(--campaign --countdown --width 1024 --batch 1536 --workers 3 --cache "$run/cache")
"$PY" scripts/train_self_imitation.py "$M/phased/demos" "${games[@]}" "${fit[@]}" \
  --epochs 210 --lr 0.00055 --output "$run/phased.pt"
"$PY" -m scripts.mcts_self_play "$run/phased.pt" --seed 314 --delays 0 1 4 12 30 \
  --workers 3 --cap 1100 --output "$run/play"
"$PY" scripts/train_self_imitation.py "$M/robust/demos" "${games[@]}" "${fit[@]}" \
  --init "$run/phased.pt" --self-play "$run/play" --epochs 195 --lr 0.00022 --output "$run/updated.pt"
"$PY" scripts/train_self_imitation.py "$M/robust/demos" "${games[@]}" "${fit[@]}" \
  --epochs 230 --lr 0.0004 --output "$run/robust.pt"
```

The update uses live search votes, successful games and extra demonstrations. The last fit starts with fresh weights. Comparing these two alone cannot isolate the effect of MCTS.

To repeat the `steady` update on Omen's 160 recorded games, use `--init "$M/phased/ram.pt" --self-play "$M/clock-play2"` together. The earlier `refined` update used those games with the old clock inputs. The previous source files are in `mcts/provenance/before-clock`.

## Archive-search baseline

Both archive policies won 100/100 games from power-on without MCTS. On independent starts at those same delays, `timed/ram.pt` cleared 2,311/3,200 and `surge/ram.pt` cleared 3,198/3,200.

```bash
C=$R/timed
"$PY" scripts/train_self_imitation.py --campaign "$C/episodes" "$R/campaign/episodes" \
  "$C"/games/start-* "$C"/openings/title-* --width 1536 --batch 3072 --epochs 350 \
  --workers 4 --cache build/verified --output runs/timed.pt
"$PY" scripts/explore_levels.py --workers 6 --prior "$R/episodes" --delays 0 1 4 --output runs/levels
"$PY" scripts/train_self_imitation.py runs/levels --workers 4 --output runs/levels.pt
```

Use `--cache build/verified` on repeated fits to reuse independent episodes. Changing the controls, starting delay, ROM, emulator build, observation or reward code invalidates those entries. Campaign training always replays the entire game. Evaluation never reads this cache.

With several `--delays`, search accepts a route only if it works from every listed start. Search tries Down at pipe entrances in 8-4 by default. Use `--pipes` to try it elsewhere. A search that exhausts its budget saves its best prefixes. Pass that directory to `--prior` to try different branches or use `--resume FILE --levels W-S` to start at a frontier. The original searches used intermediate goals for the lower passage in 4-4 and the high pipe in 8-4.

## Original trainers

PPO and distributed training enable Down when the level selection includes 8-4. Threaded PPO and distributed training accept `--no-pipes` for the older seven-action layout. The reward uses the learner's discount. A loss from spawn now returns −1 even when Mario stalls.

The trainers write an `attempts_<worker>.csv` row at each life ending. The Levels tab and `levels.csv` count fresh starts and exclude snapshot retries. PPO refreshes the CSV after each rollout. The distributed coordinator updates it every 30 seconds and on shutdown. These rates include exploration while the policy is changing. Use a frozen checkpoint to measure repeatability.

`scripts/ppo_vec_threaded.py --profile` writes `timing.jsonl` in the run directory. Exclude warm-up updates. Divide summed backend time by summed rollout and update time. Step time includes the backend, and rollout time includes the step. The native backend times the C++ step. The gym fallback includes its Python work.

On Omen, six interleaved pairs with 12 environments and 9,216 decisions per run gave a median 60.5% in the original C++ step and 74.0% after the fixes. Median throughput rose from 373 to 662 decisions/s. Host load varied. See `measurements/ppo-pairs.csv` under the run directory.

The original DDQN worker spent a median 43% in emulation with pixels and 52% with RAM across six runs each, excluding inter-worker communication. During archive search, FCEUmm took 21.83 of 22.41 seconds across six levels.

Six interleaved pairs on Omen used the initial 21-level MCTS model on the same three starts. With the preview, stepping the emulator took 47.5% of thread CPU time. Checking every move group with MCTS used a median 89.00 CPU seconds per set. Searching on predicted trouble used 14.37. The measurement includes the final check for a completed stage transition. See `measurements/time_mcts_final.json`.

The optional combined build adds the exact snapshot and threaded level APIs to the separate nes-py backend. It uses the public 9.3.1 tag and applies `patches/nes-py-9.3.1.patch` only in its temporary nes-py clone. FCEUmm uses the same pinned build as above. The runner sets the import paths for both emulators.

```bash
RUN=$(PYTHON="$PY" patches/cpu/build.sh)
"$RUN" -m pytest -q --import-mode=importlib patches/cpu/check.py
"$RUN" scripts/ppo_vec_threaded.py --help
```
