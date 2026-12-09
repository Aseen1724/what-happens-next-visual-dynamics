"""Evaluation and visual rollout demo for VisualDynamicsNet and ActionPlanner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from visual_dynamics.config import ProjectConfig
from visual_dynamics.env import TabletopEnv
from visual_dynamics.model import VisualDynamicsNet, load_checkpoint
from visual_dynamics.perception import ObjectDetector, SceneGraphEncoder
from visual_dynamics.simulator import (
    ActionPlanner,
    ForwardSimulator,
    GoalSpec,
    render_rollout_comparison,
)


def evaluate_and_demo(
    cfg: ProjectConfig,
    checkpoint_path: str,
    output_dir: str = "outputs",
    horizon: int = 4,
    num_eval_episodes: int = 20,
) -> dict[str, float]:
    """Run rollout evaluation, action planning, and save visual comparison artifacts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(checkpoint_path)
    if ckpt.exists():
        model = load_checkpoint(str(ckpt), device=device)
        print(f"Loaded checkpoint from {ckpt}")
    else:
        print(
            f"Checkpoint {ckpt} not found; initializing untrained VisualDynamicsNet for smoke demo."
        )
        model = VisualDynamicsNet(cfg.model).to(device)
        model.eval()

    env = TabletopEnv(cfg.env)
    detector = ObjectDetector(cfg.perception)
    encoder = SceneGraphEncoder(cfg.perception)
    simulator = ForwardSimulator(model, encoder=encoder, detector=detector, device=device)

    # 1. Evaluate multi-step rollout accuracy + OpenCV perception accuracy
    step1_errors: list[float] = []
    horizon_errors: list[float] = []
    detection_recalls: list[float] = []

    for ep in range(num_eval_episodes):
        init_state = env.reset(seed=1000 + ep)
        frame0 = env.render(init_state)
        detected = detector.detect(frame0, table_size=cfg.env.table_size)
        detection_recalls.append(min(1.0, len(detected) / max(1, len(init_state.objects))))

        actions = [env.sample_random_action() for _ in range(horizon)]
        gt_states = []
        for act in actions:
            gt_states.append(env.step(act))

        pred_states = simulator.rollout(init_state, actions)

        for t_idx, (gt_s, pred_s) in enumerate(zip(gt_states, pred_states)):
            errs = [
                float(np.linalg.norm(g.pos - p.pos))
                for g, p in zip(
                    sorted(gt_s.objects, key=lambda o: o.obj_id),
                    sorted(pred_s.objects, key=lambda o: o.obj_id),
                )
            ]
            if t_idx == 0:
                step1_errors.extend(errs)
            horizon_errors.extend(errs)

    # 2. Run ActionPlanner on a manipulation goal and render comparison
    plan_env = TabletopEnv(cfg.env)
    start_state = plan_env.reset(num_objects=4, seed=2026)
    target_obj = start_state.objects[0]
    goal_pos = np.clip(
        target_obj.pos + np.array([0.22, -0.18], dtype=np.float32),
        0.15,
        0.85,
    ).astype(np.float32)
    goal = GoalSpec(target_positions={target_obj.obj_id: goal_pos})

    planner = ActionPlanner(simulator, cfg.planner, seed=cfg.train.seed)
    plan_result = planner.plan(start_state, goal, horizon=horizon)

    initial_dist = float(np.linalg.norm(target_obj.pos - goal_pos))
    gt_traj = [start_state.copy()]
    for act in plan_result.best_actions:
        gt_traj.append(plan_env.step(act))
    final_gt_obj = gt_traj[-1].get_object(target_obj.obj_id)
    final_dist = (
        float(np.linalg.norm(final_gt_obj.pos - goal_pos))
        if final_gt_obj is not None
        else initial_dist
    )

    pred_traj = [start_state.copy()] + plan_result.predicted_trajectory

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    render_rollout_comparison(
        plan_env,
        gt_states=gt_traj,
        pred_states=pred_traj,
        actions=plan_result.best_actions,
        goal_positions=goal.target_positions,
        save_strip_path=out_path / "rollout_comparison.png",
        save_gif_path=out_path / "rollout.gif",
    )

    metrics = {
        "eval_episodes": num_eval_episodes,
        "perception_detection_rate": float(np.mean(detection_recalls)),
        "step1_pos_rmse": float(np.sqrt(np.mean(np.square(step1_errors)))),
        "horizon_pos_rmse": float(np.sqrt(np.mean(np.square(horizon_errors)))),
        "planner_best_cost": float(plan_result.best_cost),
        "planner_initial_goal_dist": initial_dist,
        "planner_final_goal_dist": final_dist,
    }
    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Evaluation & Demo Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Saved rollout visuals to {out_path}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Visual Dynamics evaluation & demo.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--horizon", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig.from_yaml(args.config)
    ckpt = args.checkpoint or cfg.train.checkpoint_path
    evaluate_and_demo(
        cfg=cfg,
        checkpoint_path=ckpt,
        output_dir=args.output_dir,
        horizon=args.horizon,
    )


if __name__ == "__main__":
    main()
