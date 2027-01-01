# Build the Python wrapper against the pinned FCEUmm core.
PYTHON_CMD := python3.12
PYBIND11_INCLUDE := $(shell $(PYTHON_CMD) -c 'import pybind11; print(pybind11.get_include())')
PYTHON_INCLUDE := $(shell $(PYTHON_CMD) -c 'import sysconfig; print(sysconfig.get_config_var("INCLUDEPY"))')
EXT_SUFFIX := $(shell $(PYTHON_CMD) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

CPU_FLAGS := $(if $(filter arm64 aarch64,$(shell uname -m)),-mcpu=native,-march=native)
COMMON_FLAGS := -O3 $(CPU_FLAGS) -pipe -fPIC -Wall -Wextra -Wno-unused-parameter
CXXFLAGS := -std=c++17 $(COMMON_FLAGS) -fvisibility=hidden -ffp-contract=off -MMD -MP
CFLAGS := -D_DEFAULT_SOURCE -std=c11 $(COMMON_FLAGS) -MMD -MP -Wno-sign-compare -Wno-missing-field-initializers -Wno-unused-variable
PY_INCLUDES := -I$(PYBIND11_INCLUDE) -I$(PYTHON_INCLUDE)

# On macOS, don't link Python directly
UNAME_S := $(shell uname -s)
JIT_HOST := $(and $(filter Linux Darwin,$(UNAME_S)),$(filter x86_64 aarch64 arm64,$(shell uname -m)))
CPU_JIT ?= $(or $(NROM_JIT),$(if $(JIT_HOST),1,0))
ifeq ($(UNAME_S),Linux)
    CFLAGS += -flto=1 -fno-semantic-interposition -fvisibility=hidden
endif
ifeq ($(UNAME_S),Darwin)
    LDFLAGS_EXTRA := -undefined dynamic_lookup
endif

# Profiling applies to the core and its runtime, not the Python bindings.
CFLAGS += $(PROFILE_FLAGS)
LDFLAGS_EXTRA += $(PROFILE_FLAGS)

SRC_DIR := src
BUILD_DIR := build
SINGLE_MARIO_TARGET := mario_single_env$(EXT_SUFFIX)

# FCEUMM core paths
CORE_DIR := ../libretro-fceumm/src
include ../libretro-fceumm/Makefile.common

# The Python wrapper supplies the frontend callbacks and owns the RGBX conversion.
CORE_INCLUDES := $(INCFLAGS)
CORE_DEFINES := $(filter-out -D__LIBRETRO__ -DFRONTEND_SUPPORTS_%,$(COREDEFINES))
ALL_C_SOURCES := $(filter-out $(CORE_DIR)/drivers/libretro/libretro.c $(CORE_DIR)/drivers/libretro/libretro_dipswitch.c,$(SOURCES_C))

# Build object files in build/core/ to avoid collisions
CORE_OBJS := $(patsubst %.c,$(BUILD_DIR)/core/%.o,$(notdir $(ALL_C_SOURCES)))
SINGLE_MARIO_CPP_OBJS := \
	$(BUILD_DIR)/mario.o \
	$(BUILD_DIR)/smb3.o \
	$(BUILD_DIR)/punchout.o \
	$(BUILD_DIR)/bike.o \
	$(BUILD_DIR)/fceumm_interface.o \
	$(BUILD_DIR)/mario_single_env.o \
	$(BUILD_DIR)/mario_single_env_py.o

vpath %.c $(sort $(dir $(ALL_C_SOURCES)))

.PHONY: all single_mario clean rebuild jit-mode

all: single_mario

single_mario: $(SINGLE_MARIO_TARGET)

jit-mode:
	@echo $(CPU_JIT)

# The JIT changes the shared context layout in both C and C++.
MODE_STAMP := $(BUILD_DIR)/.cpu-jit-$(CPU_JIT)
$(MODE_STAMP): | $(BUILD_DIR)
	rm -f $(BUILD_DIR)/.cpu-jit-0 $(BUILD_DIR)/.cpu-jit-1
	touch $@

$(SINGLE_MARIO_CPP_OBJS) $(CORE_OBJS): $(MODE_STAMP) Makefile ../libretro-fceumm/Makefile.common
-include $(SINGLE_MARIO_CPP_OBJS:.o=.d) $(CORE_OBJS:.o=.d)

$(SINGLE_MARIO_CPP_OBJS): | $(BUILD_DIR)
$(CORE_OBJS): | $(BUILD_DIR)/core

$(BUILD_DIR) $(BUILD_DIR)/core:
	mkdir -p $@

$(SINGLE_MARIO_TARGET): $(SINGLE_MARIO_CPP_OBJS) $(CORE_OBJS)
	$(CXX) $(CXXFLAGS) -shared $(LDFLAGS_EXTRA) -o $@ $^

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) $(PY_INCLUDES) $(CORE_INCLUDES) $(CORE_DEFINES) -c $< -o $@

$(BUILD_DIR)/core/%.o: %.c
	$(CC) $(CFLAGS) $(CORE_INCLUDES) $(CORE_DEFINES) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR) $(SINGLE_MARIO_TARGET)

rebuild: clean
	$(MAKE) all
