PYTHON ?= $(CURDIR)/.venv/bin/python
BUILD ?= $(CURDIR)/build
ROM ?= $(MARIO_ROM)
RUN ?= $(BUILD)/policy
MCTS_LEAF ?= progress
WORKERS ?= $(shell getconf _NPROCESSORS_ONLN)
export MARIO_ROM := $(ROM)
export PYTHONPATH := $(abspath $(BUILD))
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: setup native train evaluate recovery test verify

setup:
	uv sync --frozen
	$(MAKE) native

native:
	@test -f vendor/libretro-fceumm/Makefile.common || (echo "Run git submodule update --init" && exit 1)
	$(MAKE) -C vendor/fceumm-env -j$(WORKERS) PYTHON_CMD="$(PYTHON)" \
		BUILD_DIR="$(abspath $(BUILD))/obj" \
		SINGLE_MARIO_TARGET="$(abspath $(BUILD))/mario_single_env$$($(PYTHON) -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"

train: native
	$(PYTHON) -m mario_rl.train --out "$(RUN)" --workers $(WORKERS) --leaf "$(MCTS_LEAF)"

evaluate: native
	$(PYTHON) -m mario_rl.evaluate "$(RUN)/policy.pt" --out "$(RUN)/repeat" --workers $(WORKERS)

recovery: native
	$(PYTHON) -m mario_rl.recovery "$(RUN)/policy.pt" --out "$(RUN)/recovery" --workers $(WORKERS)

test: native
	$(PYTHON) -m pytest -q

verify: native
	@test -f "$(RUN)/policy.pt" || (echo "Run make train first" && exit 1)
	MARIO_RUN="$(abspath $(RUN))" $(PYTHON) -m pytest -q
