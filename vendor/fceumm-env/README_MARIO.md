# MarioSingleEnv

Follow the [FCEUmm build instructions](../../docs/level-training.md#build-fceumm) from the MarioRL root. Load `mario_single_env` from the directory the builder prints.

Each instance owns an emulator context. Search workers can restore a snapshot in a planning instance while the live game keeps its own state.

The older vector wrapper sources depend on a separate vector emulator that is absent from this repository.
