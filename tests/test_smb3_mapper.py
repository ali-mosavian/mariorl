"""An MMC3 rewind must restore the live tile layout as well as internal NES RAM."""

import os

import mario_single_env as native
import numpy as np
import pytest
from mario_single_env import MarioSingleEnv

pytestmark = pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")


def test_search_rewinds_match_uninterrupted_rendering_including_mapped_ram() -> None:
    rendered, search = (MarioSingleEnv(os.environ["SMB3_ROM"]) for _ in range(2))
    # Tagged saves were being serialized at every four-frame search decision.
    assert search.search_state()[0] == 0
    assert search.save_state().tobytes().startswith(b"FCS")
    assert search.jit_active == rendered.jit_active == native.cpu_jit
    # From power-on through the first map, stage entry, a collision and return to the map.
    inputs = bytearray(1440)
    inputs[120] = inputs[240] = 8
    inputs[600], inputs[635], inputs[670] = 128, 16, 1
    inputs[840:1100] = bytes([130]) * 260
    layouts = set()
    for i, button in enumerate(inputs):
        rendered.step_raw_render(button)
        search.step_raw(button)
        if i % 60 == 59:
            saved = search.save_state()
            for _ in range(75):
                search.step_raw(131)
            search.load_state(saved)
            np.testing.assert_array_equal(search.save_state(), rendered.save_state())
            assert search.jit_active == rendered.jit_active == native.cpu_jit
            layout = search.cartridge_ram()
            assert isinstance(layout, bytes)
            assert len(layout) == 8192
            assert layout == rendered.cartridge_ram()
            layouts.add(layout)
    assert len(layouts) > 2
    assert rendered.ram_buffer()[0x736] == 3
