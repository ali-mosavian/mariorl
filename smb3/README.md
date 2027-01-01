# Super Mario Bros. 3

Train one network from independent starts across eight worlds or from a continuous World 1 campaign. A separate controller handles the map and dialogue.

## Setup

Use the repository's [setup](../README.md#run) and your own NES ROM. Only `SMB3_ROM` is needed for these targets. The ROM SHA-256 is `6ea0777ca520ba7ad7b0ea0f6452140d59aa0b1dffe5045cb1e8020dde10c267`.

```sh
export SMB3_ROM=/absolute/path/to/super-mario-bros-3.nes
export SMB3_RUN="$PWD/build/smb3"
make setup
```

## All worlds

The teacher selects a world and cursor position before entering each stage. The game loads the room and opponents. Mario starts small. A clear counts only after a rendered replay matches the search state and the game confirms the exit. Course totals include map encounters. These starts measure individual stages, not a single life from power-on.

Run one survey on each host with the same seed, frame total and shares. Set `--shard` to 0, 1 and 2 respectively. The global total includes building the catalog on every host, MCTS, opening replays and rendered verification. A restore costs no emulated frames. A partial rollout at the cutoff contributes no label. All completed visits remain available for training.

```sh
python -m smb3.survey --out part-0 --shard 0 --shares 4 2 1 --frames 40000000 --plans 320 --seed 300001
python -m smb3.dataset --out demos part-0 part-1 part-2
python -m smb3.pretrain --source demos --out fitted --device cuda
python -m smb3.benchmark --source demos --policy fitted/policy.pt --out evaluation --frames 5000000
```

Gather the three output directories on the learner before merging. For one host, omit `--shares` and `--shard` and pass just that directory to the merger. To retry unsolved stages, use a fresh seed and `--weights demos/weights.json --openings demos/openings.json --detours --limit 12000`. Merge all original and retry shards together before fitting. The inputs from a failed run supply a rewindable prefix. They become imitation targets only as part of a complete verified win.

Each fit plots return and greedy clears in `rewards.png`. Selection uses the zero-delay starts. The benchmark spends a separate allowance on unseen delays, larger shifts and forced errors. It excludes a final incomplete attempt from the score. For an overall frame limit, deduct all survey and fit totals from the allowance before benchmarking.

## All-world self-play with a physical frame budget

Pass the same frozen checkpoint to each survey shard. This switches from the rewindable teacher to first-life policy and value search. Every other trial schedules a four-frame mistake. Start delays and mistake positions stay outside the blind test set. Quota cutoffs retain the completed search visits and contribute no imitation targets.

```sh
python -m smb3.survey --out play-0 --shard 0 --shares 4 2 1 --frames 100000000 --seed 3000000 --limit 12000 --actor fitted/policy.pt
python -m smb3.dataset --out replay play-0 play-1 play-2
python -m smb3.pretrain --source replay --out updated --actor fitted/policy.pt --experts fitted --passes 1 --device cuda
```

Run the first command once per host with its own shard number and output directory. Merge on the learner. The learner checks the collection checkpoint against each plan and carries forward verified examples from `experts.npz`. Use a new seed, the updated model and its expert directory for the next round. Policy-only evaluation has a separate frame counter.

## Time bonus

Add `--time-bonus 0.001` to an actor survey to award 1 plus 0.001 per timer unit left on each verified clear. A death gives −1. A stall or cutoff gives zero. The game can convert the clock to points before the exit, so search and independent rendered replay record the clock at the start of the clear.

MCTS compares winning branches within the simulation budget. Positive rollout scores are divided by the maximum possible win return for that start to fit the bounded value head. The distributed [training recipe](../recipes/smb3/README.md) records the unscaled returns.

## Timed collection

Use the same future Unix timestamp and duration on every machine. Assign disjoint offsets, for example 0, 32 and 48 for 32, 16 and 8 workers. Start the processes early enough to load the maps and workers before the clock starts.

```sh
python -m smb3.timed --start "$START" --seconds 300 --slots 56 --offset 0 --workers 32 --out timed-0
python -m smb3.dataset --out timed-demos timed-0 timed-1 timed-2
```

`window.json` reports emulator frames during the shared interval. A replay mismatch is logged under `rejected` and excluded from training. Its frames still count. The local monotonic deadline applies inside native rollouts and replay. `timing.json` includes the earlier map setup. `throughput.csv` samples the physical frame meter every half second. Combine simultaneous counts over one wall interval. Rendered frames are a subset of the total.

## World 1 campaign

The campaign starts at power-on and ends on the first failure or entry into World 2.

```sh
make smb3-teacher
make smb3-train
make smb3-selfplay SMB3_ARGS="--seed 20001"
make smb3-play
make smb3-verify
make smb3-audit
```

Set `SMB3_RUN` to a new directory for each experiment. `WORKERS` defaults to the host CPU count. Tinytim used 32 workers and CUDA. The teacher searches 32 attempts per course by default. Change `SMB3_ATTEMPTS` to override it. The pinned FCEUmm includes the pending DMC sample in snapshots. Rebuild older snapshots by replaying the inputs.

For just the uninterrupted rendered run, set `SMB3_MODEL` to any directory containing `policy.pt` and run `make smb3-play`. It prints the results without opening a window. No teacher files, rewinds or search are used in this mode.

## Distributed self-play

Install the same checkout and ROM on each host. Use a private encrypted network and the same random hex key in `~/.config/mariorl/cluster.key` on all hosts. Use at least 32 hex characters. Keep the key private.

Start the learner on the machine with the teacher data and pretrained model.

```sh
make smb3-selfplay SMB3_HOST=tinytim SMB3_ARGS="--seed 20001 --frames 10000000 --rounds 4"
```

On each additional host, join with `make smb3-join SMB3_HOST=tinytim`. Use `SMB3_ARGS` on both sides to override `--port` or `--key-file`. Only controller inputs, start descriptions, model weights and search traces cross the network. Each worker reconstructs its starts and verifies their digests.

The [C++ search](../vendor/fceumm-env/src/smb3/tree.h) saves the state after each distinct controller decision. The next search can reuse the chosen subtree if the whole save and previous input match. Each new button selects a transition. A different button starts a new branch. Every policy call, search visit and training example is retained. Rendered verification always plays the inputs again.

The Make targets default to `MKL_CBWR=COMPATIBLE`. On AVX-512 hosts, a worker tests the packed layers against PyTorch before running the ReLU encoder in a single native call. Each checkpoint caches its own recent action and value predictions.

The live budget is split across courses. A job that finishes early returns unused frames. A lost lease is reissued with the same seed.

Each round's `status.json` reports accepted gameplay as `live_fps` and all emulator steps across hosts as `native_fps`. Both use collection wall time. Rendered frames are included in the emulator count. Branch lengths include shared controller prefixes, which the emulator can run once. Wait for `counters_complete` before comparing rates.

In `selfplay/summary.json`, `collection_fps` and `native_collection_fps` cover collection alone. The summary's `live_fps` also includes preparation, updates, rendered checks and plots. The final audit and blind evaluations run separately.

## What learns

1. The teacher navigates the map and searches from emulator snapshots. It may rewind failed attempts. A second console replays the chosen inputs with full rendering. Clears require a changed panel, defeated opponent or rescued king and world advance. Only the controller log and start digests are needed to reconstruct the campaign.
2. Every four frames the policy reads RAM, nearby objects, local terrain and the previous input. The network predicts one of nine actions, a position value and an outcome for each action. Imitation uses verified wins. The two other heads learn from every rollout, including shared prefixes, revisits and abandoned branches. Each present outcome gets equal loss weight, then each visit, then each decision in that visit.
3. Rehearsal fits one uninterrupted winning route per start and the first search horizon after each recovered mistake. A recovery cannot replace a complete route. Conflicting observations favor the continuous campaign. The search heads are refitted with the shared representation frozen.
4. Self-play uses one life per attempt. MCTS runs up to 16 simulations over three 24-frame segments. The first simulation follows the policy. Live leaf scores combine 75% progress with 25% learned value. Search intervenes on danger, persistent stalls or a verified finish. Half the scheduled starts include a forced four-frame mistake. Successful recoveries supply imitation examples with the forced input removed.
5. The latest model starts the next round. Selection for `policy.pt` prefers an uninterrupted clear, then more wins on training conditions. `history.json` and `rewards.png` record the candidates. Mean return scores a win as +1, a death as −1 and an unfinished attempt as 0.

## Evaluation

After selection, repeat the same blind tests on both checkpoints.

```sh
make smb3-evaluate SMB3_MODEL="$SMB3_RUN/pretrained"
make smb3-evaluate
```

Each `evaluation/summary.json` separates practice, ten unseen delays, five larger shifts, forced mistakes and one continuous campaign. A scheduled mistake counts toward recovery only if the player reaches it. The individual JSON files retain every attempt. Delays are native NES frames. Mistake positions are zero-based decisions.

`make smb3-audit` checks the saved search paths and replays every accepted episode on the learner. It compares observations, terminal outcomes, branch counts and the live frame budget with the training records. Seeds fix job inputs. Different processors can still disagree on close action scores.

`make smb3-rehearse` rebuilds the demonstrations from recorded wins and repeats the final rehearsal from the same pre-rehearsal checkpoint. It compares the two policies on training conditions without collecting new episodes. Pass `SMB3_ARGS="--round 1"` to replay an earlier round.
