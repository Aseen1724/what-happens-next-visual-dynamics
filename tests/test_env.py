"""Tests for the synthetic 2D tabletop physics & manipulation environment."""

from __future__ import annotations

import numpy as np

from visual_dynamics.config import EnvConfig
from visual_dynamics.env import Action, ActionType, SceneObject, SceneState, TabletopEnv


def test_env_reset_and_render():
    cfg = EnvConfig(image_width=128, image_height=128, min_objects=3, max_objects=5, seed=7)
    env = TabletopEnv(cfg)
    state = env.reset(num_objects=4)

    assert len(state.objects) == 4
    frame = env.render(state, show_velocity=True)
    assert frame.shape == (128, 128, 3)
    assert frame.dtype == np.uint8


def test_push_and_collision_transfer():
    env = TabletopEnv(EnvConfig(seed=1))
    obj_a = SceneObject(
        obj_id=0,
        color_name="red",
        shape="circle",
        pos=np.array([0.30, 0.50], dtype=np.float32),
        vel=np.zeros(2, dtype=np.float32),
        radius=0.06,
    )
    obj_b = SceneObject(
        obj_id=1,
        color_name="blue",
        shape="square",
        pos=np.array([0.43, 0.50], dtype=np.float32),
        vel=np.zeros(2, dtype=np.float32),
        radius=0.06,
    )
    env.set_state(SceneState(objects=[obj_a, obj_b]))

    next_state = env.step(
        Action(
            action_type=ActionType.PUSH,
            origin=(0.30, 0.50),
            vector=(0.40, 0.0),
            target_obj_id=0,
        )
    )
    next_a = next_state.get_object(0)
    next_b = next_state.get_object(1)
    assert next_a is not None and next_b is not None
    assert next_a.pos[0] > 0.30
    assert next_b.pos[0] > 0.43  # collision impulse transferred to obj_b


def test_stack_and_grasp_actions():
    env = TabletopEnv(EnvConfig(seed=2))
    obj_a = SceneObject(
        obj_id=0,
        color_name="green",
        shape="square",
        pos=np.array([0.25, 0.25], dtype=np.float32),
        vel=np.zeros(2, dtype=np.float32),
        radius=0.05,
    )
    obj_b = SceneObject(
        obj_id=1,
        color_name="yellow",
        shape="circle",
        pos=np.array([0.50, 0.50], dtype=np.float32),
        vel=np.zeros(2, dtype=np.float32),
        radius=0.06,
    )
    env.set_state(SceneState(objects=[obj_a, obj_b]))

    stacked_state = env.step(
        Action(
            action_type=ActionType.STACK,
            origin=(0.25, 0.25),
            vector=(0.25, 0.25),
            target_obj_id=0,
        )
    )
    top = stacked_state.get_object(0)
    assert top is not None
    assert top.stacked_on == 1
    assert top.z_layer == 1
    assert np.allclose(top.pos, stacked_state.get_object(1).pos, atol=1e-4)

    grasped_state = env.step(
        Action(
            action_type=ActionType.GRASP,
            origin=(0.50, 0.50),
            vector=(0.20, -0.10),
            target_obj_id=0,
        )
    )
    moved_top = grasped_state.get_object(0)
    assert moved_top is not None
    assert moved_top.stacked_on is None
    assert moved_top.pos[0] > 0.60


def test_generate_dataset():
    env = TabletopEnv(EnvConfig(image_width=64, image_height=64, seed=11))
    transitions = env.generate_dataset(num_episodes=3, steps_per_episode=4)
    assert len(transitions) == 12
    assert transitions[0].frame_t.shape == (64, 64, 3)
    assert transitions[0].action.to_array().shape == (9,)
