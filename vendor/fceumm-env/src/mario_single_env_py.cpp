// mario_single_env_py.cpp - Pybind11 bindings for MarioSingleEnv

#include "mario_single_env.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

PYBIND11_MODULE(mario_single_env, m) {
    m.doc() = "MarioSingleEnv - Lightweight single-instance Mario FCEUMM "
              "environment for MCTS. headless by default, minimal Python overhead.";

    py::class_<MarioSingleEnv>(m, "MarioSingleEnv")
        .def(
            py::init<const std::string &>(),
            py::arg("rom_path"),
            "Create a single Mario environment.\n\n"
            "Args:\n"
            "  rom_path: Path to Super Mario Bros ROM file"
        )
        .def(
            "reset",
            &MarioSingleEnv::reset,
            py::arg("world"),
            py::arg("level"),
            "Reset to level start using cached snapshot.\n\n"
            "Args:\n"
            "  world: World number (1-8)\n"
            "  level: Level number (1-4)"
        )
        .def(
            "warm_up",
            &MarioSingleEnv::warm_up,
            py::arg("world"),
            py::arg("level"),
            "Navigate menus to reach gameplay for the given level (slow).\n\n"
            "Args:\n"
            "  world: World number (1-8)\n"
            "  level: Level number (1-4)"
        )
        .def(
            "step",
            [](MarioSingleEnv &self, int action_idx, int frame_skip) {
                const auto r = self.step(action_idx, frame_skip);
                return py::make_tuple(r.reward, r.terminated, r.flag_get, r.x_pos);
            },
            py::arg("action_idx"),
            py::arg("frame_skip") = 4,
            "Step frame_skip NES frames without video output.\n\n"
            "Args:\n"
            "  action_idx: Action index (0-6, maps to NES controller byte)\n"
            "  frame_skip: Number of NES frames to repeat the action (default: 4)\n\n"
            "Returns:\n"
            "  (reward, terminated, flag_get, x_pos): tuple"
        )
        .def(
            "step_render",
            [](MarioSingleEnv &self, int action_idx, int frame_skip) {
                const auto r = self.step_render(action_idx, frame_skip);
                return py::make_tuple(r.reward, r.terminated, r.flag_get, r.x_pos);
            },
            py::arg("action_idx"),
            py::arg("frame_skip") = 4,
            "Step frame_skip NES frames, rendering the final frame.\n\n"
            "Same as step() but writes RGBX pixels to the framebuffer "
            "on the last sub-frame.\n\n"
            "Args:\n"
            "  action_idx: Action index (0-6)\n"
            "  frame_skip: Number of NES frames (default: 4)\n\n"
            "Returns:\n"
            "  (reward, terminated, flag_get, x_pos): tuple"
        )
        .def(
            "step_raw",
            &MarioSingleEnv::step_raw,
            py::arg("nes_byte"),
            "Step one NES frame with a raw controller byte (for TAS replay).\n\n"
            "Args:\n"
            "  nes_byte: Raw NES joypad byte (bit0=A, bit1=B, bit2=Select, "
            "bit3=Start, bit4=Up, bit5=Down, bit6=Left, bit7=Right)"
        )
        .def(
            "step_raw_render",
            &MarioSingleEnv::step_raw_render,
            py::arg("nes_byte"),
            "Step one NES frame with a raw controller byte, rendering the frame.\n\n"
            "Args:\n"
            "  nes_byte: Raw NES joypad byte"
        )
        .def(
            "ram_buffer",
            &MarioSingleEnv::ram_buffer,
            "Zero-copy view of the 2KB NES RAM.\n\n"
            "Returns:\n"
            "  uint8[2048] NES RAM"
        )
        .def(
            "step_raw",
            &MarioSingleEnv::step_raw,
            py::arg("nes_byte"),
            "Step one NES frame with a raw controller byte (for TAS replay).\n\n"
            "Args:\n"
            "  nes_byte: Raw NES joypad byte (bit0=A, bit1=B, bit2=Sel, "
            "bit3=Start, bit4=Up, bit5=Down, bit6=Left, bit7=Right)"
        )
        .def(
            "step_raw_render",
            &MarioSingleEnv::step_raw_render,
            py::arg("nes_byte"),
            "Step one NES frame with a raw controller byte, rendering the frame.\n\n"
            "Same as step_raw() but writes RGBX pixels to the framebuffer."
        )
        .def(
            "ram_buffer",
            &MarioSingleEnv::ram_buffer,
            "Zero-copy view of the 2KB NES RAM.\n\n"
            "Returns:\n"
            "  uint8[2048] array pointing into emulator RAM"
        )
        .def(
            "save_state",
            &MarioSingleEnv::save_state,
            "Serialize emulator state to a numpy uint8 array.\n\n"
            "Returns:\n"
            "  uint8 array: serialized emulator state"
        )
        .def(
            "load_state",
            &MarioSingleEnv::load_state,
            py::arg("state"),
            "Restore emulator state from a numpy uint8 array.\n\n"
            "Args:\n"
            "  state: uint8 array from save_state()"
        )
        .def(
            "render_screen",
            &MarioSingleEnv::render_screen,
            "Render current state to framebuffer without advancing the game.\n"
            "Internally saves state, renders one NOOP frame, restores state."
        )
        .def(
            "screen_buffer",
            &MarioSingleEnv::screen_buffer,
            "Zero-copy view of the RGBX framebuffer.\n\n"
            "Returns:\n"
            "  uint8[240, 256, 4] RGBX framebuffer"
        )
        // Game state property getters (cheap RAM reads)
        .def_property_readonly("x_pos", &MarioSingleEnv::x_pos)
        .def_property_readonly("y_pos", &MarioSingleEnv::y_pos)
        .def_property_readonly("time", &MarioSingleEnv::time)
        .def_property_readonly("score", &MarioSingleEnv::score)
        .def_property_readonly("coins", &MarioSingleEnv::coins)
        .def_property_readonly("life", &MarioSingleEnv::life)
        .def_property_readonly("world", &MarioSingleEnv::world)
        .def_property_readonly("stage", &MarioSingleEnv::stage)
        .def_property_readonly("player_status", &MarioSingleEnv::player_status)
        .def_property_readonly("player_state", &MarioSingleEnv::player_state)
        .def_property_readonly("is_dead", &MarioSingleEnv::is_dead)
        .def_property_readonly("is_dying", &MarioSingleEnv::is_dying)
        .def_property_readonly("flag_get", &MarioSingleEnv::flag_get)
        .def_property_readonly("done", &MarioSingleEnv::done);
}
