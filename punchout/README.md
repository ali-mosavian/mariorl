# Punch-Out!!

One network beat all 14 opponents in 104,574 frames from power-on. It chose all 4,874 moves from RAM with a single forward pass each. A fixed controller handles menus and waits between rounds. The evaluator renders every frame and never restores a snapshot.

## Rebuild

Use a fresh output directory and a local US Mike Tyson's Punch-Out!! cartridge dump. [game.py](game.py) checks its SHA-256. From the repository root on Linux with CUDA, run

```sh
git submodule update --init
make setup
export PUNCHOUT_ROM=/absolute/path/to/punchout.nes
export PYTHONPATH="$PWD/build" MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
. .venv/bin/activate
run=build/punchout
python -m punchout.collect --out "$run/source" --workers 32
python -m punchout.train "$run"/source/search-* --out "$run/model"
python -m punchout.evaluate "$run/model/policy.pt" --out "$run/game"
cmp "$run/model/teacher.pads" "$run/game/campaign.pads"
python -m punchout.robustness "$run/model/policy.pt" "$run/game/campaign.pads" --out "$run/trials.json"
```

Search uses the native JIT and MCTS with save and restore. Every attempt is replayed with rendering and checked against its final emulator state. The fastest verified win without an opening delay advances the campaign.

The teacher recorded 490 wins, 73 losses and 9 cutoffs over 572 attempts. All 23,230,276 tree edges train gain and damage risk. Visits are balanced across opponent, result and gain sign. Only winning actions train imitation. The last pass rehearses the selected campaign. See `model/rewards.png` for greedy scores during training.

An independent rebuild on Tinytim reproduced all 5,148 saved arrays and all 14 model tensors. The greedy controls exactly matched the selected demonstrations. The policy won 42/210 starts delayed by an odd number of frames from 1 to 29 and 26/70 fights with one changed move. Each test starts from the original opening bell.
