#include "mario_single_env.h"
#include "bike_inputs.h"

void bind_meter(uint64_t *data);

PYBIND11_MODULE(mario_single_env, m) {
    m.def("bike_inputs", &bike::inputs, py::arg("ram").noconvert(), py::arg("course"));
    m.def("measure", [module = m](py::array_t<uint64_t, py::array::c_style> counter) {
        if (counter.size() != 4 || !counter.writeable() || reinterpret_cast<uintptr_t>(counter.data()) % alignof(uint64_t))
            throw std::invalid_argument("Expected four aligned writable counters");
        module.attr("_frames") = counter;
        bind_meter(counter.mutable_data());
    }, py::arg("counter").noconvert());

    py::class_<MarioSingleEnv>(m, "MarioSingleEnv")
        .def(py::init<const std::string &>())
        .def("reset", &MarioSingleEnv::reset)
        .def("step_raw", &MarioSingleEnv::emulate_frame)
        .def("step_raw_render", &MarioSingleEnv::emulate_frame_render)
        .def_readwrite("capture_rgb", &MarioSingleEnv::capture_rgb)
        .def_property_readonly("nrom_jit_active", &MarioSingleEnv::nrom_jit_active)
        .def("search_state", &MarioSingleEnv::search_state)
        .def("bike_segment", &MarioSingleEnv::bike_segment)
        .def("ram_buffer", &MarioSingleEnv::ram_buffer)
        .def("screen_buffer", &MarioSingleEnv::screen_buffer)
        .def("save_state", &MarioSingleEnv::save_state)
        .def("load_state", &MarioSingleEnv::load_state, py::arg("state").noconvert())
        .def_property_readonly("x_pos", &MarioSingleEnv::x_pos)
        .def_property_readonly("y_pos", &MarioSingleEnv::y_pos)
        .def_property_readonly("world", &MarioSingleEnv::world)
        .def_property_readonly("stage", &MarioSingleEnv::stage)
        .def_property_readonly("player_state", &MarioSingleEnv::player_state)
        .def_property_readonly("time", &MarioSingleEnv::time)
        .def_property_readonly("is_dead", &MarioSingleEnv::is_dead)
        .def_property_readonly("is_dying", &MarioSingleEnv::is_dying)
        .def_property_readonly("flag_get", &MarioSingleEnv::flag_get);
}
