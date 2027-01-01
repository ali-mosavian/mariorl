PYTHON ?= $(CURDIR)/.venv/bin/python
BUILD ?= $(CURDIR)/build
ROM ?= $(MARIO_ROM)
RUN ?= $(BUILD)/policy
SMB3_RUN ?= $(BUILD)/smb3
SMB3_TEACHER ?= $(SMB3_RUN)/teacher
SMB3_ACTOR ?= $(SMB3_RUN)/pretrained
SMB3_PLAY ?= $(SMB3_RUN)/selfplay
SMB3_MODEL ?= $(SMB3_PLAY)
SMB3_WORKER ?= $(SMB3_RUN)/worker
BIKE_RUN ?= $(BUILD)/excitebike
BIKE_MODEL ?= $(BIKE_RUN)
BIKE_ROUND ?= 10
BIKE_PLAY ?= $(BIKE_RUN)/selfplay-100M
BIKE_BENCH ?= $(BUILD)/bike-benchmark
BIKE_PGO ?= 0
BIKE_NATIVE := $(if $(filter 1,$(BIKE_PGO)),bike-pgo,native)
BIKE_LIB := $(abspath $(BUILD)$(if $(filter 1,$(BIKE_PGO)),/bike-pgo))
MCTS_LEAF ?= progress
WORKERS ?= $(shell getconf _NPROCESSORS_ONLN)
export MARIO_ROM := $(ROM)
export PYTHONPATH := $(abspath $(BUILD))
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: setup native train evaluate recovery test verify bike bike-recovery bike-evaluate bike-confirm bike-verify bike-selfplay bike-join bike-status bike-pgo bike-rehearse bike-benchmark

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

.PHONY: smb3-teacher smb3-train smb3-selfplay smb3-join smb3-play smb3-evaluate smb3-verify smb3-audit smb3-rehearse

smb3-train smb3-selfplay smb3-rehearse: export NUMPY_MADVISE_HUGEPAGE ?= 0
smb3-%: export MKL_CBWR ?= COMPATIBLE

smb3-teacher: native
	$(PYTHON) -m smb3.teacher --workers $(WORKERS) --out "$(SMB3_TEACHER)" \
		$(if $(SMB3_ATTEMPTS),--attempts $(SMB3_ATTEMPTS)) $(SMB3_ARGS)

smb3-train: native
	$(PYTHON) -m smb3.train --workers $(WORKERS) --source "$(SMB3_TEACHER)" --out "$(SMB3_ACTOR)" $(SMB3_ARGS)

smb3-selfplay: native
	$(PYTHON) -m smb3.loop --workers $(WORKERS) --source "$(SMB3_TEACHER)" --actor "$(SMB3_ACTOR)" \
		--out "$(SMB3_PLAY)" $(if $(SMB3_HOST),--listen "$(SMB3_HOST)") $(SMB3_ARGS)

smb3-join: native
	$(PYTHON) -m smb3.cluster "$(SMB3_HOST)" --workers $(WORKERS) --out "$(SMB3_WORKER)" $(SMB3_ARGS)

smb3-play: native
	$(PYTHON) -m smb3.evaluate "$(SMB3_MODEL)/policy.pt" --workers 1 --out "$(SMB3_MODEL)/campaign" $(SMB3_ARGS)

smb3-evaluate: native
	$(PYTHON) -m smb3.evaluate "$(SMB3_MODEL)/policy.pt" --workers $(WORKERS) --source "$(SMB3_TEACHER)" \
		--out "$(SMB3_MODEL)/evaluation" $(SMB3_ARGS)

smb3-verify: native
	@test -f "$(SMB3_ROM)" && test -f "$(SMB3_MODEL)/policy.pt" || (echo "Set SMB3_ROM and SMB3_MODEL" && exit 1)
	SMB3_TEACHER="$(abspath $(SMB3_TEACHER))" SMB3_POLICY="$(abspath $(SMB3_MODEL))/policy.pt" \
		$(PYTHON) -m pytest -q tests/test_smb3*.py

smb3-audit: native
	$(PYTHON) -m smb3.audit --source "$(SMB3_TEACHER)" --actor "$(SMB3_ACTOR)" --run "$(SMB3_PLAY)" \
		--workers $(WORKERS) --out "$(SMB3_PLAY)/audit" $(SMB3_ARGS)

smb3-rehearse: native
	$(PYTHON) -m smb3.rehearse --source "$(SMB3_TEACHER)" --actor "$(SMB3_ACTOR)" --run "$(SMB3_PLAY)" \
		--workers $(WORKERS) --out "$(SMB3_RUN)/rehearsal" $(SMB3_ARGS)

# Large replay arrays can stall on Linux while the kernel tries to allocate contiguous 2 MiB pages.
bike bike-recovery bike-selfplay: export NUMPY_MADVISE_HUGEPAGE ?= 0

bike: native
	$(PYTHON) -m excitebike.train --out "$(BIKE_RUN)" --workers $(WORKERS) $(BIKE_ARGS)

bike-recovery: native
	$(PYTHON) -m excitebike.train --out "$(BIKE_RUN)/recovery" --workers $(WORKERS) \
		--source "$(BIKE_RUN)" --actor "$(BIKE_RUN)/policy.pt" $(BIKE_ARGS)

bike-pgo:
	$(PYTHON) -m excitebike.pgo --out "$(abspath $(BUILD))/bike-pgo" --workers $(WORKERS)

bike-benchmark: $(BIKE_NATIVE)
	PYTHONPATH="$(BIKE_LIB)" $(PYTHON) -m excitebike.benchmark --actor "$(BIKE_MODEL)" \
		--out "$(BIKE_BENCH)" --workers $(WORKERS) $(BIKE_ARGS)

bike-selfplay: $(BIKE_NATIVE)
	PYTHONPATH="$(BIKE_LIB)" $(PYTHON) -m excitebike.loop --source "$(BIKE_RUN)" --actor "$(BIKE_RUN)/recovery" \
		--out "$(BIKE_PLAY)" --workers $(WORKERS) $(if $(BIKE_HOST),--listen "$(BIKE_HOST)") $(BIKE_ARGS)

bike-join: $(BIKE_NATIVE)
	PYTHONPATH="$(BIKE_LIB)" $(PYTHON) -m excitebike.cluster join "$(BIKE_HOST)" --workers $(WORKERS) --out "$(BUILD)/bike-worker" $(BIKE_ARGS)

bike-status:
	@python3 -m excitebike.remote "$(BIKE_HOST)" $(BIKE_ARGS)

bike-rehearse: native
	$(PYTHON) -m excitebike.rehearse --source "$(BIKE_RUN)" --run "$(BIKE_PLAY)" \
		--round $(BIKE_ROUND) --out "$(BIKE_RUN)/rehearsal-$(BIKE_ROUND)" --workers $(WORKERS) $(BIKE_ARGS)

bike-evaluate: native
	$(PYTHON) -m excitebike.evaluate "$(BIKE_MODEL)/policy.pt" --out "$(BIKE_MODEL)/repeat" --workers $(WORKERS)

bike-confirm: native
	$(PYTHON) -m excitebike.evaluate "$(BIKE_MODEL)/policy.pt" --confirm --out "$(BIKE_MODEL)/confirmation" --workers $(WORKERS)

bike-verify: native
	EXCITEBIKE_DATA="$(abspath $(BIKE_RUN))" EXCITEBIKE_POLICY="$(abspath $(BIKE_MODEL))/policy.pt" \
		EXCITEBIKE_SELFPLAY="$(wildcard $(abspath $(BIKE_MODEL))/selfplay)" \
		EXCITEBIKE_ACTOR="$(if $(wildcard $(BIKE_MODEL)/prediction.pt),$(abspath $(BIKE_MODEL)))" \
		$(PYTHON) -m pytest -q tests/test_bike.py tests/test_bike_loop.py tests/test_bike_rehearsal.py tests/test_bike_cluster.py tests/test_bike_transitions.py tests/test_bike_native.py
