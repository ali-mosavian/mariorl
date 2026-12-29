# Makefile for fceumm_env pybind11 extension modules
#
# Targets:
#   make              - Build all modules
#   make single       - Build single-instance module (fceumm_env, dlopen-based)
#   make vec          - Build vectorized module (fceumm_vec_env, statically linked)
#   make mario        - Build Mario wrapper module (mario_fceumm_env, with game logic)
#   make clean        - Remove build artifacts
#   make rebuild      - Clean + build all

PYTHON_CMD := python3.12
PYBIND11_INCLUDE := $(shell $(PYTHON_CMD) -c 'import pybind11; print(pybind11.get_include())')
PYTHON_INCLUDE := $(shell $(PYTHON_CMD) -c 'import sysconfig; print(sysconfig.get_config_var("INCLUDEPY"))')
EXT_SUFFIX := $(shell $(PYTHON_CMD) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

CC := gcc
CXX := g++
COMMON_FLAGS := -O3 -march=native -pipe -fPIC -Wall -Wextra -Wno-unused-parameter
CXXFLAGS := -std=c++17 $(COMMON_FLAGS)
CFLAGS := -std=c11 $(COMMON_FLAGS) -Wno-sign-compare -Wno-missing-field-initializers -Wno-unused-variable
PY_INCLUDES := -I$(PYBIND11_INCLUDE) -I$(PYTHON_INCLUDE)

# On macOS, don't link Python directly
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LDFLAGS_EXTRA := -undefined dynamic_lookup
endif

# ============================================================================
# Single-instance module (fceumm_env) - dlopen-based, unchanged
# ============================================================================

SRC_DIR := src
BUILD_DIR := build
SINGLE_TARGET := fceumm_env$(EXT_SUFFIX)
SINGLE_SRC := $(SRC_DIR)/fceumm_env.cpp
SINGLE_OBJ := $(BUILD_DIR)/fceumm_env.o

# ============================================================================
# Vectorized module (fceumm_vec_env) - statically linked with FCEUMM core
# ============================================================================

VEC_TARGET := fceumm_vec_env$(EXT_SUFFIX)

# ============================================================================
# Mario wrapper module (mario_fceumm_env) - vectorized env with game logic
# ============================================================================

MARIO_TARGET := mario_fceumm_env$(EXT_SUFFIX)

# FCEUMM core paths
CORE_DIR := ../libretro-fceumm/src
LIBRETRO_COMM_DIR := $(CORE_DIR)/drivers/libretro/libretro-common

# Include paths for FCEUMM core headers
CORE_INCLUDES := \
	-I$(CORE_DIR) \
	-I$(CORE_DIR)/drivers/libretro \
	-I$(LIBRETRO_COMM_DIR)/include \
	-I$(CORE_DIR)/input \
	-I$(CORE_DIR)/boards

# Core defines (match Makefile.common, but exclude frontend pixel format)
CORE_DEFINES := \
	-DPATH_MAX=1024 \
	-DFCEU_VERSION_NUMERIC=9813

# FCEUMM core C sources (excluding libretro.c and libretro_dipswitch.c)
CORE_SOURCES_C := \
	$(wildcard $(CORE_DIR)/input/*.c) \
	$(CORE_DIR)/boards/datalatch.c \
	$(CORE_DIR)/boards/mmc3.c \
	$(CORE_DIR)/cart.c \
	$(CORE_DIR)/cheat.c \
	$(CORE_DIR)/crc32.c \
	$(CORE_DIR)/fceu-endian.c \
	$(CORE_DIR)/fceu-memory.c \
	$(CORE_DIR)/fceu.c \
	$(CORE_DIR)/fceumm_context.c \
	$(CORE_DIR)/file.c \
	$(CORE_DIR)/filter.c \
	$(CORE_DIR)/general.c \
	$(CORE_DIR)/input.c \
	$(CORE_DIR)/md5.c \
	$(CORE_DIR)/palette.c \
	$(CORE_DIR)/ppu.c \
	$(CORE_DIR)/sound.c \
	$(CORE_DIR)/state.c \
	$(CORE_DIR)/video.c \
	$(CORE_DIR)/vsuni.c \
	$(CORE_DIR)/ines.c \
	$(CORE_DIR)/x6502.c

# libretro-common utility sources (needed for memstream, file_stream, etc.)
COMM_SOURCES_C := \
	$(LIBRETRO_COMM_DIR)/compat/compat_posix_string.c \
	$(LIBRETRO_COMM_DIR)/compat/compat_snprintf.c \
	$(LIBRETRO_COMM_DIR)/compat/compat_strcasestr.c \
	$(LIBRETRO_COMM_DIR)/compat/compat_strl.c \
	$(LIBRETRO_COMM_DIR)/compat/fopen_utf8.c \
	$(LIBRETRO_COMM_DIR)/encodings/encoding_utf.c \
	$(LIBRETRO_COMM_DIR)/file/file_path.c \
	$(LIBRETRO_COMM_DIR)/file/file_path_io.c \
	$(LIBRETRO_COMM_DIR)/streams/file_stream.c \
	$(LIBRETRO_COMM_DIR)/streams/file_stream_transforms.c \
	$(LIBRETRO_COMM_DIR)/streams/memory_stream.c \
	$(LIBRETRO_COMM_DIR)/string/stdstring.c \
	$(LIBRETRO_COMM_DIR)/time/rtime.c \
	$(LIBRETRO_COMM_DIR)/vfs/vfs_implementation.c

ALL_C_SOURCES := $(CORE_SOURCES_C) $(COMM_SOURCES_C)

# Build object files in build/core/ to avoid collisions
CORE_OBJS := $(patsubst %.c,$(BUILD_DIR)/core/%.o,$(notdir $(ALL_C_SOURCES)))
VEC_CPP_OBJS := \
	$(BUILD_DIR)/fceumm_interface.o \
	$(BUILD_DIR)/vector_emulator.o \
	$(BUILD_DIR)/fceumm_vec_env.o
MARIO_CPP_OBJS := \
	$(BUILD_DIR)/fceumm_interface.o \
	$(BUILD_DIR)/vector_emulator.o \
	$(BUILD_DIR)/mario_vec_env.o \
	$(BUILD_DIR)/mario_vec_env_py.o

# Create a mapping from source name to path for the pattern rule
# We use vpath to let make find the .c files
vpath %.c $(sort $(dir $(ALL_C_SOURCES)))

# ============================================================================
# Targets
# ============================================================================

.PHONY: all single vec mario clean rebuild

all: single vec mario

single: $(BUILD_DIR) $(SINGLE_TARGET)

vec: $(BUILD_DIR) $(BUILD_DIR)/core $(VEC_TARGET)

mario: $(BUILD_DIR) $(BUILD_DIR)/core $(MARIO_TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/core:
	mkdir -p $(BUILD_DIR)/core

# --- Single-instance module ---

$(SINGLE_TARGET): $(SINGLE_OBJ)
	$(CXX) $(CXXFLAGS) -shared -ldl $(LDFLAGS_EXTRA) -o $@ $^

$(SINGLE_OBJ): $(SINGLE_SRC)
	$(CXX) $(CXXFLAGS) $(PY_INCLUDES) -c $< -o $@

# --- Vectorized module ---

$(VEC_TARGET): $(VEC_CPP_OBJS) $(CORE_OBJS)
	$(CXX) $(CXXFLAGS) -shared -pthread $(LDFLAGS_EXTRA) -o $@ $^

$(BUILD_DIR)/fceumm_interface.o: $(SRC_DIR)/fceumm_interface.cpp $(SRC_DIR)/fceumm_interface.h
	$(CXX) $(CXXFLAGS) $(PY_INCLUDES) $(CORE_INCLUDES) $(CORE_DEFINES) -c $< -o $@

$(BUILD_DIR)/vector_emulator.o: $(SRC_DIR)/vector_emulator.cpp $(SRC_DIR)/vector_emulator.h $(SRC_DIR)/fceumm_interface.h $(SRC_DIR)/lockfree_sync.h $(SRC_DIR)/cpu_topology.h
	$(CXX) $(CXXFLAGS) $(PY_INCLUDES) $(CORE_INCLUDES) $(CORE_DEFINES) -pthread -c $< -o $@

$(BUILD_DIR)/fceumm_vec_env.o: $(SRC_DIR)/fceumm_vec_env.cpp $(SRC_DIR)/vector_emulator.h $(SRC_DIR)/cpu_topology.h
	$(CXX) $(CXXFLAGS) $(PY_INCLUDES) $(CORE_INCLUDES) $(CORE_DEFINES) -pthread -c $< -o $@

# --- Mario wrapper module ---

$(MARIO_TARGET): $(MARIO_CPP_OBJS) $(CORE_OBJS)
	$(CXX) $(CXXFLAGS) -shared -pthread $(LDFLAGS_EXTRA) -o $@ $^

$(BUILD_DIR)/mario_vec_env.o: $(SRC_DIR)/mario_vec_env.cpp $(SRC_DIR)/mario_vec_env.h $(SRC_DIR)/mario_game.h $(SRC_DIR)/vector_emulator.h
	$(CXX) $(CXXFLAGS) $(PY_INCLUDES) $(CORE_INCLUDES) $(CORE_DEFINES) -pthread -c $< -o $@

$(BUILD_DIR)/mario_vec_env_py.o: $(SRC_DIR)/mario_vec_env_py.cpp $(SRC_DIR)/mario_vec_env.h
	$(CXX) $(CXXFLAGS) $(PY_INCLUDES) -c $< -o $@

$(BUILD_DIR)/core/%.o: %.c
	$(CC) $(CFLAGS) $(CORE_INCLUDES) $(CORE_DEFINES) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR) $(SINGLE_TARGET) $(VEC_TARGET) $(MARIO_TARGET)

rebuild: clean all
