// mario_vec_env_py.cpp - Pybind11 bindings for VectorMarioFCEUMMEnv

#include "mario_vec_env.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(mario_fceumm_env, m) {
    m.doc() = "VectorMarioFCEUMMEnv - Super Mario Bros vectorized environment with FCEUMM backend";

    // LevelMode enum
    py::enum_<LevelMode>(m, "LevelMode", "Level selection mode for Mario environment")
        .value("SINGLE", LevelMode::SINGLE, "Play one specific level")
        .value("SEQUENTIAL", LevelMode::SEQUENTIAL, "Play levels in order")
        .value("RANDOM", LevelMode::RANDOM, "Random level on each reset")
        .export_values();

    // VectorMarioFCEUMMEnv class
    py::class_<VectorMarioFCEUMMEnv>(m, "VectorMarioFCEUMMEnv")
        .def(
            py::init<
                const std::string &,
                int,
                LevelMode,
                std::array<uint8_t, 2>,
                bool,
                float,
                float,
                float
            >(),
            py::arg("rom_path"),
            py::arg("num_envs"),
            py::arg("level_mode") = LevelMode::SINGLE,
            py::arg("default_level") = std::array<uint8_t, 2>{1, 1},
            py::arg("auto_reset") = true,
            py::arg("death_penalty") = -500.0f,
            py::arg("reward_min") = -15.0f,
            py::arg("reward_max") = 15.0f,
            "Create vectorized Mario environment.\n\n"
            "Args:\n"
            "  rom_path: Path to Super Mario Bros ROM file\n"
            "  num_envs: Number of parallel environments\n"
            "  level_mode: Level selection mode (SINGLE/SEQUENTIAL/RANDOM)\n"
            "  default_level: (world, level) tuple (e.g., (1, 1) for World 1-1)\n"
            "                 World: 1-8, Level: 1-4\n"
            "  auto_reset: Automatically reset terminated environments\n"
            "  death_penalty: Reward penalty for death (default: -500)\n"
            "  reward_min: Minimum reward clipping (default: -15)\n"
            "  reward_max: Maximum reward clipping (default: 15)"
        )
        .def(
            "step",
            &VectorMarioFCEUMMEnv::step,
            py::arg("actions"),
            "Step all environments in parallel.\n\n"
            "Args:\n"
            "  actions: uint8 array of length num_envs (NES controller bytes)\n\n"
            "Returns:\n"
            "  (rewards, terminated, truncated, info): Tuple of arrays/dicts\n"
            "    - rewards: float32[num_envs] - reward for each env\n"
            "    - terminated: bool[num_envs] - episode done flags\n"
            "    - truncated: bool[num_envs] - always False (not used)\n"
            "    - info: dict[int, dict] - per-env info dicts with keys:\n"
            "        score, time, coins, life, world, stage, area,\n"
            "        x_pos, y_pos, player_status, player_state, flag_get\n"
            "      If auto_reset=True and env terminated, also includes:\n"
            "        final_observation, final_info"
        )
        .def(
            "reset",
            &VectorMarioFCEUMMEnv::reset,
            "Reset all environments to their initial levels.\n\n"
            "Returns:\n"
            "  (info,): Tuple with single element (info dict)"
        )
        .def(
            "screen_buffer",
            &VectorMarioFCEUMMEnv::screen_buffer,
            "Get stacked screen buffers.\n\n"
            "Returns:\n"
            "  uint8[num_envs, 240, 256, 4] - RGBX framebuffers"
        )
        .def(
            "collect_info",
            &VectorMarioFCEUMMEnv::collect_info,
            "Collect info dict for all environments.\n\n"
            "Returns:\n"
            "  dict[int, dict] - per-env info dicts"
        )
        .def(
            "dump_state",
            &VectorMarioFCEUMMEnv::dump_state,
            py::arg("idx"),
            "Dump emulator state for environment idx.\n\n"
            "Args:\n"
            "  idx: Environment index\n\n"
            "Returns:\n"
            "  uint8 array - serialized state"
        )
        .def(
            "load_state",
            &VectorMarioFCEUMMEnv::load_state,
            py::arg("idx"),
            py::arg("state"),
            "Load emulator state for environment idx.\n\n"
            "Args:\n"
            "  idx: Environment index\n"
            "  state: uint8 array - serialized state from dump_state()"
        )
        .def(
            "close",
            &VectorMarioFCEUMMEnv::close,
            "Close the environment and free resources."
        )
        .def_property_readonly(
            "num_envs",
            &VectorMarioFCEUMMEnv::num_envs,
            "Number of parallel environments"
        )
        .def_property_readonly(
            "level_mode",
            &VectorMarioFCEUMMEnv::level_mode,
            "Level selection mode"
        );
}
