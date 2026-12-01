"""Simulation tests: 10-seed x 50-step determinism, zero state leakage, and policy solvability."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from ewr import FORBIDDEN_OBS_FIELDS, FORBIDDEN_OBS_SUBSTRINGS
from sim import MuJoCoWorld, RandomPolicy, make_expert_policy
from sim.templates import build_drawer_ewr, build_pick_place_ewr, build_push_ewr


@pytest.mark.parametrize(
    "builder",
    [build_push_ewr, build_pick_place_ewr, build_drawer_ewr],
    ids=["push", "pick_place", "drawer"],
)
def test_10_seed_x_50_step_deterministic_replay(builder) -> None:
    ewr = builder()
    world_a = MuJoCoWorld(ewr)
    world_b = MuJoCoWorld(ewr)

    for seed in range(10):
        rng = np.random.default_rng(5000 + seed)
        actions = rng.uniform(-1.0, 1.0, size=(50, 4))

        trace_a = world_a.replay({"seed": seed, "actions": actions})
        trace_b = world_b.replay(
            {
                "seed": seed,
                "actions": actions,
                "qpos_traj": trace_a["qpos_traj"],
                "qvel_traj": trace_a["qvel_traj"],
            }
        )
        assert trace_b["max_qpos_diff"] < 1e-12
        assert trace_b["max_qvel_diff"] < 1e-12


@pytest.mark.parametrize(
    "builder",
    [build_push_ewr, build_pick_place_ewr, build_drawer_ewr],
    ids=["push", "pick_place", "drawer"],
)
def test_static_and_dynamic_anti_leakage(builder) -> None:
    # Static check: get_policy_observation source must not emit forbidden literal keys.
    src = inspect.getsource(MuJoCoWorld.get_policy_observation)
    for forbidden in ("\"object_id\"", "\"world_template_id\"", "\"is_success\"", "\"is_failure\""):
        assert forbidden not in src

    # Dynamic check: inspect returned dict keys across reset + 20 steps.
    ewr = builder()
    world = MuJoCoWorld(ewr)
    world.reset(0)
    rpol = RandomPolicy(seed=7)

    for step_idx in range(20):
        obs = world.get_policy_observation()
        assert set(obs.keys()) == set(ewr.observation.fields)
        for key, val in obs.items():
            low = key.lower()
            assert low not in FORBIDDEN_OBS_FIELDS
            assert not any(sub in low for sub in FORBIDDEN_OBS_SUBSTRINGS)
            assert isinstance(val, np.ndarray)
            assert np.all(np.isfinite(val))
        world.step(rpol.act(obs))


@pytest.mark.parametrize(
    "builder",
    [build_push_ewr, build_pick_place_ewr, build_drawer_ewr],
    ids=["push", "pick_place", "drawer"],
)
def test_expert_succeeds_and_random_fails(builder) -> None:
    ewr = builder()
    world = MuJoCoWorld(ewr)

    expert_wins = 0
    for seed in range(3):
        world.reset(seed)
        expert = make_expert_policy(ewr)
        expert.reset()
        obs = world.get_policy_observation()
        for _ in range(ewr.task.max_steps):
            obs, _, term, trunc, info = world.step(expert.act(obs))
            if info["is_success"]:
                expert_wins += 1
                break
            if term or trunc:
                break
    assert expert_wins == 3

    random_wins = 0
    for seed in range(5):
        world.reset(seed)
        rpol = RandomPolicy(seed=200 + seed)
        obs = world.get_policy_observation()
        for _ in range(ewr.task.max_steps):
            obs, _, term, trunc, info = world.step(rpol.act(obs))
            if info["is_success"]:
                random_wins += 1
                break
            if term or trunc:
                break
    assert random_wins <= 1
