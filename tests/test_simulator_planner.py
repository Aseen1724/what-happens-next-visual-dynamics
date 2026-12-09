"""Tests for action-conditioned forward simulation and goal-directed planning."""

from __future__ import annotations

import numpy as np

from visual_dynamics.config import EnvConfig, ModelConfig, PlannerConfig
from visual_dynamics.env import Action, ActionType, SceneObject, SceneState, TabletopEnv
from visual_dynamics.model import VisualDynamicsNet
from visual_dynamics.simulator import (
    ActionPlanner,
    ForwardSimulator,
    GoalSpec,
    render_rollout_comparison,
)


def test_forward_simulator_rollout_and_from_image():
    env = TabletopEnv(EnvConfig(image_width=128, image_height=128, seed=15))
    state = env.reset(num_objects=3)
    frame = env.render(state)

    model = VisualDynamicsNet(
        ModelConfig(node_hidden_dim=32, edge_hidden_dim=32, num_message_passing_steps=2)
    )
    sim = ForwardSimulator(model)

    actions = [
        Action(ActionType.PUSH, origin=(0.5, 0.5), vector=(0.1, 0.0)),
        Action(ActionType.PULL, origin=(0.5, 0.5), vector=(-0.1, 0.1)),
    ]
    traj = sim.rollout(state, actions)
    assert len(traj) == 2
    assert len(traj[0].objects) == 3

    detected_init, img_traj = sim.rollout_from_image(frame, actions)
    assert len(detected_init.objects) == 3
    assert len(img_traj) == 2


def test_action_planner_selects_lowest_cost_plan(tmp_path):
    env = TabletopEnv(EnvConfig(image_width=128, image_height=128, seed=21))
    obj_a = SceneObject(
        obj_id=0,
        color_name="red",
        shape="circle",
        pos=np.array([0.30, 0.30], dtype=np.float32),
        vel=np.zeros(2, dtype=np.float32),
        radius=0.06,
    )
    obj_b = SceneObject(
        obj_id=1,
        color_name="blue",
        shape="square",
        pos=np.array([0.70, 0.70], dtype=np.float32),
        vel=np.zeros(2, dtype=np.float32),
        radius=0.06,
    )
    state = SceneState(objects=[obj_a, obj_b])
    goal = GoalSpec(target_positions={0: np.array([0.60, 0.50], dtype=np.float32)})

    model = VisualDynamicsNet(
        ModelConfig(node_hidden_dim=32, edge_hidden_dim=32, num_message_passing_steps=2)
    )
    sim = ForwardSimulator(model)
    planner = ActionPlanner(sim, PlannerConfig(horizon=2, num_candidates=16), seed=42)

    result = planner.plan(state, goal)
    assert len(result.best_actions) == 2
    assert len(result.all_costs) == 16
    assert result.best_cost == min(result.all_costs)

    strip_path = tmp_path / "strip.png"
    gif_path = tmp_path / "rollout.gif"
    frames = render_rollout_comparison(
        env,
        gt_states=[state, state],
        pred_states=result.predicted_trajectory,
        actions=result.best_actions,
        goal_positions=goal.target_positions,
        save_strip_path=strip_path,
        save_gif_path=gif_path,
    )
    assert len(frames) == 2
    assert strip_path.exists()
    assert gif_path.exists()
