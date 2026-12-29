"""Contract tests for `scripts/muzero_mcts.py` core learning semantics."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np


def _load_muzero_mcts_module():
    """Load `scripts/muzero_mcts.py` with a stubbed C++ env dependency."""
    if "mario_single_env" not in sys.modules:
        stub = types.ModuleType("mario_single_env")
        stub.MarioSingleEnv = object
        sys.modules["mario_single_env"] = stub

    module_path = Path(__file__).resolve().parents[2] / "scripts" / "muzero_mcts.py"
    module_name = "scripts_muzero_mcts_contract"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _make_transition_sample(module, value_target: float):
    """Create a minimal `TransitionSample` suitable for replay-buffer tests."""
    return module.TransitionSample(
        obs=np.zeros((12, 64, 64), dtype=np.uint8),
        action_history=np.zeros((12, 7), dtype=np.float32),
        actions=np.array([1, 2], dtype=np.int64),
        rewards=np.array([1.0, -0.5], dtype=np.float32),
        dones=np.array([0.0, 1.0], dtype=np.float32),
        policy_target=np.ones(7, dtype=np.float32) / 7.0,
        value_target=value_target,
    )


def test_backprop_uses_discounted_edge_rewards_per_path() -> None:
    """Backpropagates discounted returns using per-edge rewards along the path."""
    module = _load_muzero_mcts_module()

    cfg = module.Config(rom_path="dummy", discount=0.9, chunk_size=2)
    mcts = module.MuZeroMCTS.__new__(module.MuZeroMCTS)
    mcts.cfg = cfg
    mcts.nodes = [
        module.MCTSNode(),
        module.MCTSNode(predicted_reward=2.0),
        module.MCTSNode(predicted_reward=3.0),
    ]

    mcts._backprop([0, 1, 2], 10.0)

    gamma_k = cfg.discount ** cfg.chunk_size  # 0.81
    expected_node2 = 10.0
    expected_node1 = 3.0 + gamma_k * expected_node2
    expected_node0 = 2.0 + gamma_k * expected_node1

    assert mcts.nodes[2].total_value == expected_node2
    assert mcts.nodes[1].total_value == expected_node1
    assert mcts.nodes[0].total_value == expected_node0
    assert mcts.nodes[0].visits == 1
    assert mcts.nodes[1].visits == 1
    assert mcts.nodes[2].visits == 1


def test_replay_buffer_add_replaces_existing_state_not_max_only() -> None:
    """Latest sample for an existing state replaces prior value targets."""
    module = _load_muzero_mcts_module()

    rb = module.ReplayBuffer(capacity=8)
    rb.add(_make_transition_sample(module, value_target=10.0))
    rb.add(_make_transition_sample(module, value_target=5.0))

    assert len(rb) == 1
    assert rb.data[0].value_target == 5.0


def test_replay_refresh_values_accepts_non_monotonic_updates() -> None:
    """Graph refresh rewrites value targets even when the value decreases."""
    module = _load_muzero_mcts_module()

    rb = module.ReplayBuffer(capacity=8)
    sample = _make_transition_sample(module, value_target=10.0)
    rb.add(sample)

    obs_hash = rb._obs_hash(sample.obs)
    updated = rb.refresh_values({obs_hash: 4.0})

    assert updated == 1
    assert rb.data[0].value_target == 4.0


def test_dynamics_chunk_reward_uses_discounted_return() -> None:
    """Dynamics chunk expansion computes per-step discounted chunk return."""
    module = _load_muzero_mcts_module()

    mcts = module.MuZeroMCTS.__new__(module.MuZeroMCTS)
    mcts.cfg = module.Config(rom_path="dummy", discount=0.9, chunk_size=3)

    rewards = iter([1.0, 2.0, 3.0])

    def _fake_step(latent, action, gru_hidden):
        return latent, gru_hidden, next(rewards), 0.0

    mcts._dynamics_step = _fake_step

    _, _, chunk_ret, _ = mcts._dynamics_expand_chunk(
        np.zeros(4, dtype=np.float32),
        [0, 1, 2],
        np.zeros(4, dtype=np.float32),
    )

    assert chunk_ret == 1.0 + 0.9 * 2.0 + (0.9**2) * 3.0


def test_emulator_chunk_reward_uses_discounted_return() -> None:
    """Emulator chunk execution computes per-step discounted chunk return."""
    module = _load_muzero_mcts_module()

    mcts = module.MuZeroMCTS.__new__(module.MuZeroMCTS)
    mcts.cfg = module.Config(rom_path="dummy", discount=0.9, chunk_size=3)
    mcts.total_env_steps = 0

    class _Env:
        def __init__(self):
            self._i = 0
            self._rewards = [1.0, 2.0, 3.0]

        def step_action(self, a):
            r = self._rewards[self._i]
            self._i += 1
            return r, False, False, self._i * 10

    mcts.env = _Env()

    chunk_ret, x_pos, terminated, flag, _ = mcts._execute_chunk_emulator([0, 1, 2])

    assert chunk_ret == 1.0 + 0.9 * 2.0 + (0.9**2) * 3.0
    assert x_pos == 30
    assert not terminated
    assert not flag
    assert mcts.total_env_steps == 3


def test_emulator_leaf_bootstrap_prefers_graph_value_without_xpos_surrogate() -> None:
    """Non-terminal emulator leaves bootstrap from graph value directly."""
    module = _load_muzero_mcts_module()

    mcts = module.MuZeroMCTS.__new__(module.MuZeroMCTS)
    mcts.cfg = module.Config(
        rom_path="dummy",
        discount=0.9,
        chunk_size=1,
        iterations_per_commit=1,
        max_children=1,
        max_tree_nodes=10,
    )
    mcts.rng = np.random.default_rng(0)
    mcts.networks = None
    mcts.device = None
    mcts.total_env_steps = 0
    mcts.dynamics_expansions = 0
    mcts.emulator_expansions = 0

    root = module.MCTSNode(
        expansions_left=1,
        emu_state=np.zeros(1, dtype=np.uint8),
        action_history=np.zeros((12, 7), dtype=np.float32),
        latent=np.zeros(4, dtype=np.float32),
        gru_hidden=np.zeros(4, dtype=np.float32),
        x_pos=100,
    )
    mcts.nodes = [root]
    mcts.free_list = []
    mcts.root = 0

    # Infrastructure methods not relevant to this contract
    mcts._sample_chunk = lambda policy_probs: [1]
    mcts._predict = lambda latent, gru: (np.ones(7, dtype=np.float32) / 7.0, 0.0)
    mcts._encode_observation = lambda: (np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32))
    mcts._do_commit = lambda buffer, use_network: None

    # Non-terminal edge with reward 2.0
    mcts._execute_chunk_emulator = lambda chunk: (2.0, 130, False, False, [])
    mcts._graph_leaf_value = lambda: 50.0
    mcts._xpos_value_emu = lambda from_x: (_ for _ in ()).throw(AssertionError("xpos fallback should not be used"))

    captured: dict[str, float] = {}

    def _capture_backprop(path, leaf_value):
        captured["leaf_value"] = leaf_value

    mcts._backprop = _capture_backprop

    class _Env:
        def load_state(self, s):
            return None

        def load_action_history(self, ah):
            return None

    mcts.env = _Env()

    mcts.search_and_commit_once(buffer=None, use_network=False)

    assert captured["leaf_value"] == 50.0


def test_emulator_leaf_bootstrap_falls_back_to_zero_without_graph() -> None:
    """If graph value is unknown in emulator search, bootstrap falls back to 0."""
    module = _load_muzero_mcts_module()

    mcts = module.MuZeroMCTS.__new__(module.MuZeroMCTS)
    mcts.cfg = module.Config(
        rom_path="dummy",
        discount=0.9,
        chunk_size=1,
        iterations_per_commit=1,
        max_children=1,
        max_tree_nodes=10,
    )
    mcts.rng = np.random.default_rng(0)
    mcts.networks = None
    mcts.device = None
    mcts.total_env_steps = 0
    mcts.dynamics_expansions = 0
    mcts.emulator_expansions = 0

    root = module.MCTSNode(
        expansions_left=1,
        emu_state=np.zeros(1, dtype=np.uint8),
        action_history=np.zeros((12, 7), dtype=np.float32),
        latent=np.zeros(4, dtype=np.float32),
        gru_hidden=np.zeros(4, dtype=np.float32),
        x_pos=100,
    )
    mcts.nodes = [root]
    mcts.free_list = []
    mcts.root = 0

    mcts._sample_chunk = lambda policy_probs: [1]
    mcts._predict = lambda latent, gru: (np.ones(7, dtype=np.float32) / 7.0, 0.0)
    mcts._encode_observation = lambda: (np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32))
    mcts._do_commit = lambda buffer, use_network: None

    mcts._execute_chunk_emulator = lambda chunk: (2.0, 130, False, False, [])
    mcts._graph_leaf_value = lambda: None
    mcts._xpos_value_emu = lambda from_x: (_ for _ in ()).throw(AssertionError("xpos fallback should not be used"))

    captured: dict[str, float] = {}

    def _capture_backprop(path, leaf_value):
        captured["leaf_value"] = leaf_value

    mcts._backprop = _capture_backprop

    class _Env:
        def load_state(self, s):
            return None

        def load_action_history(self, ah):
            return None

    mcts.env = _Env()

    mcts.search_and_commit_once(buffer=None, use_network=False)

    assert captured["leaf_value"] == 0.0


def test_train_muzero_runs_ten_full_passes_per_round() -> None:
    """Training performs exactly 10 full-data passes per round."""
    module = _load_muzero_mcts_module()

    cfg = module.Config(rom_path="dummy", batch_size=64, passes_per_round=10)

    class _DummyBuffer:
        def __len__(self):
            return 128

        def make_muzero_batch(self, indices, device, chunk_size):
            return {}

    class _DummyNet(module.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = module.nn.Parameter(module.torch.tensor(1.0))

        def compute_loss(self, batch):
            tl = self.w * 0.0 + 1.0
            return tl, tl, tl, tl

    buffer = _DummyBuffer()
    net = _DummyNet()
    opt = module.torch.optim.SGD(net.parameters(), lr=0.1)

    stats = module.train_muzero(
        cfg=cfg,
        networks=net,
        optimizer=opt,
        buffer=buffer,
        device=module.torch.device("cpu"),
        tqdm_disable=True,
    )

    # 128 samples / 64 batch = 2 batches per pass; 10 passes => 20 batches.
    assert stats.epochs == 10
    assert stats.batches == 20


def test_train_muzero_still_trains_when_buffer_smaller_than_batch() -> None:
    """Small buffers still run 10 passes using an effective smaller batch size."""
    module = _load_muzero_mcts_module()

    cfg = module.Config(rom_path="dummy", batch_size=256, passes_per_round=10)

    class _DummyBuffer:
        def __len__(self):
            return 48

        def make_muzero_batch(self, indices, device, chunk_size):
            return {}

    class _DummyNet(module.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = module.nn.Parameter(module.torch.tensor(1.0))

        def compute_loss(self, batch):
            tl = self.w * 0.0 + 1.0
            return tl, tl, tl, tl

    buffer = _DummyBuffer()
    net = _DummyNet()
    opt = module.torch.optim.SGD(net.parameters(), lr=0.1)

    stats = module.train_muzero(
        cfg=cfg,
        networks=net,
        optimizer=opt,
        buffer=buffer,
        device=module.torch.device("cpu"),
        tqdm_disable=True,
    )

    assert stats.epochs == 10
    assert stats.batches == 10


def test_cosine_scheduler_reaches_base_lr_and_stays_there() -> None:
    """Cosine LR decays from start to base in N steps, then clamps at base."""
    module = _load_muzero_mcts_module()

    p = module.nn.Parameter(module.torch.tensor(1.0))
    opt = module.torch.optim.SGD([p], lr=1.0)
    sched = module.build_cosine_lr_scheduler(
        optimizer=opt,
        start_lr=1.0,
        base_lr=0.2,
        decay_steps=4,
    )

    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        p.grad = module.torch.tensor(0.0)
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])

    assert abs(lrs[0] - 1.0) < 1e-9
    assert abs(lrs[4] - 0.2) < 1e-9
    assert abs(lrs[-1] - 0.2) < 1e-9


def test_train_muzero_steps_lr_scheduler_per_batch() -> None:
    """Training steps LR scheduler once per optimizer update."""
    module = _load_muzero_mcts_module()

    cfg = module.Config(
        rom_path="dummy",
        batch_size=64,
        passes_per_round=2,
        chunk_size=2,
    )

    class _DummyBuffer:
        def __len__(self):
            return 128

        def make_muzero_batch(self, indices, device, chunk_size):
            return {}

    class _DummyNet(module.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = module.nn.Parameter(module.torch.tensor(1.0))

        def compute_loss(self, batch):
            tl = self.w * 0.0 + 1.0
            return tl, tl, tl, tl

    buffer = _DummyBuffer()
    net = _DummyNet()
    opt = module.torch.optim.SGD(net.parameters(), lr=1.0)
    sched = module.build_cosine_lr_scheduler(
        optimizer=opt,
        start_lr=1.0,
        base_lr=0.2,
        decay_steps=4,
    )

    stats = module.train_muzero(
        cfg=cfg,
        networks=net,
        optimizer=opt,
        buffer=buffer,
        device=module.torch.device("cpu"),
        tqdm_disable=True,
        lr_scheduler=sched,
    )

    assert stats.batches == 4
    assert abs(opt.param_groups[0]["lr"] - 0.2) < 1e-9


def test_train_muzero_uses_train_unroll_steps_not_chunk_size() -> None:
    """Training batch builder should receive `train_unroll_steps`."""
    module = _load_muzero_mcts_module()

    cfg = module.Config(
        rom_path="dummy",
        chunk_size=5,
        train_unroll_steps=17,
        batch_size=64,
        passes_per_round=1,
    )

    class _DummyBuffer:
        def __init__(self):
            self.seen_chunk_sizes = []

        def __len__(self):
            return 128

        def make_muzero_batch(self, indices, device, chunk_size):
            self.seen_chunk_sizes.append(int(chunk_size))
            return {}

    class _DummyNet(module.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = module.nn.Parameter(module.torch.tensor(1.0))

        def compute_loss(self, batch):
            tl = self.w * 0.0 + 1.0
            return tl, tl, tl, tl

    buffer = _DummyBuffer()
    net = _DummyNet()
    opt = module.torch.optim.SGD(net.parameters(), lr=0.1)

    _ = module.train_muzero(
        cfg=cfg,
        networks=net,
        optimizer=opt,
        buffer=buffer,
        device=module.torch.device("cpu"),
        tqdm_disable=True,
    )

    assert buffer.seen_chunk_sizes
    assert set(buffer.seen_chunk_sizes) == {17}


def test_graph_leaf_value_tracks_hit_and_miss_counters() -> None:
    """Graph bootstrap lookup increments hit/miss debug counters."""
    module = _load_muzero_mcts_module()

    mcts = module.MuZeroMCTS.__new__(module.MuZeroMCTS)
    mcts.cfg = module.Config(rom_path="dummy")
    mcts.graph_leaf_hits = 0
    mcts.graph_leaf_misses = 0

    class _Env:
        def capture_single_frame(self):
            return np.zeros((3, 64, 64), dtype=np.uint8)

    mcts.env = _Env()
    mcts.graph = module.StateGraph(discount=0.997, chunk_size=10)

    frame = mcts.env.capture_single_frame()
    obs = module.MarioEnvAdapter.flatten_frame_stack(
        np.stack([frame] * mcts.cfg.frame_stack, axis=0)
    )
    h = mcts._obs_hash(obs)
    mcts.graph.cached_values[h] = 42.0

    v_hit = mcts._graph_leaf_value()
    assert v_hit == 42.0
    assert mcts.graph_leaf_hits == 1
    assert mcts.graph_leaf_misses == 0

    mcts.graph.cached_values.clear()
    v_miss = mcts._graph_leaf_value()
    assert v_miss is None
    assert mcts.graph_leaf_hits == 1
    assert mcts.graph_leaf_misses == 1


def test_do_commit_rebuilds_tree_after_non_terminal_commit() -> None:
    """Each non-terminal commit should re-encode and rebuild root tree state."""
    module = _load_muzero_mcts_module()

    mcts = module.MuZeroMCTS.__new__(module.MuZeroMCTS)
    mcts.cfg = module.Config(
        rom_path="dummy",
        chunk_size=2,
        checkpoint_every_px=40,
        stall_threshold=5,
    )
    mcts.pending_segments = [[]]
    mcts.networks = object()  # truthy so use_network=True path is realistic
    mcts.nodes = [module.MCTSNode(), module.MCTSNode()]
    mcts.root = 0
    mcts.total_committed = 0
    mcts.best_x = 100
    mcts.commits_since_progress = 0
    mcts.last_cp_x = 0
    mcts.done = False
    mcts.flag = False
    mcts.backtrack_count = 0
    mcts.terminal_commit_count = 0
    mcts.checkpoints = []

    root = mcts.nodes[0]
    child = mcts.nodes[1]
    root.children = [1]
    root.x_pos = 100
    root.emu_state = np.array([1], dtype=np.uint8)
    root.action_history = np.zeros((12, 7), dtype=np.float32)
    child.actions = [1, 2]
    child.terminal = False
    child.flag_get = False

    class _Env:
        def __init__(self):
            self._x_pos = 130
            self.env = self

        @property
        def x_pos(self):
            return self._x_pos

        def load_state(self, s):
            return None

        def load_action_history(self, ah):
            return None

        def dump_state(self):
            return np.array([2], dtype=np.uint8)

        def current_action_history(self):
            return np.zeros((12, 7), dtype=np.float32)

    mcts.env = _Env()
    mcts.free_subtree = lambda idx: None
    mcts._execute_chunk_emulator = lambda actions: (1.0, 130, False, False, [])
    mcts._encode_observation = lambda: (np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32))

    rebuild_calls = []
    mcts._rebuild_tree = lambda lat, gru: rebuild_calls.append((lat.copy(), gru.copy()))
    mcts._handle_backtrack = lambda: (_ for _ in ()).throw(AssertionError("should not backtrack"))

    mcts._do_commit(buffer=None, use_network=True)

    assert len(rebuild_calls) == 1
    assert mcts.done is False
    assert mcts.flag is False
