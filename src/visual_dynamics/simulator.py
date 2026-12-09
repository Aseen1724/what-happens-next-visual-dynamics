"""Action-conditioned forward simulator, goal-directed planner, and rollout visualizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from visual_dynamics.config import PlannerConfig
from visual_dynamics.env import Action, ActionType, SceneObject, SceneState, TabletopEnv
from visual_dynamics.model import VisualDynamicsNet
from visual_dynamics.perception import ObjectDetector, SceneGraphEncoder


@dataclass
class GoalSpec:
    """Target scene specification for action planning."""

    target_positions: dict[int, np.ndarray] = field(default_factory=dict)
    desired_stacks: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class PlanResult:
    """Output of ActionPlanner containing the selected action sequence and diagnostics."""

    best_actions: list[Action]
    best_cost: float
    predicted_trajectory: list[SceneState]
    all_costs: list[float]


class ForwardSimulator:
    """Auto-regressive forward simulator using a learned VisualDynamicsNet."""

    def __init__(
        self,
        model: VisualDynamicsNet,
        encoder: SceneGraphEncoder | None = None,
        detector: ObjectDetector | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.encoder = encoder or SceneGraphEncoder()
        self.detector = detector or ObjectDetector()
        self.device = torch.device(device)

    @torch.no_grad()
    def predict_step(self, state: SceneState, action: Action) -> SceneState:
        """Predict the next SceneState given the current SceneState and a candidate Action."""
        if not state.objects:
            return state.copy()

        graph = self.encoder.encode(state)
        node_f = graph.node_features.unsqueeze(0).to(self.device)
        edge_f = graph.edge_features.unsqueeze(0).to(self.device)
        action_t = torch.from_numpy(action.to_array()).unsqueeze(0).to(self.device)
        mask = torch.ones((1, len(graph.obj_ids)), device=self.device, dtype=torch.float32)

        out = self.model(node_f, edge_f, action_t, mask)

        pred_pos = out["pred_pos"][0].cpu().numpy() * state.table_size
        pred_vel = out["pred_vel"][0].cpu().numpy()
        stack_node_probs = torch.sigmoid(out["stack_node_logits"][0]).cpu().numpy()
        stack_edge_probs = torch.sigmoid(out["next_stack_logits"][0]).cpu().numpy()

        sorted_objs = sorted(state.objects, key=lambda o: o.obj_id)
        next_objects: list[SceneObject] = []

        for idx, obj in enumerate(sorted_objs):
            margin = obj.radius + 0.01
            pos_clamped = np.clip(
                pred_pos[idx], margin, state.table_size - margin
            ).astype(np.float32)
            vel_arr = pred_vel[idx].astype(np.float32)

            is_stacked = bool(stack_node_probs[idx] > 0.5)
            stacked_on: int | None = None
            z_layer = 0
            if is_stacked and len(sorted_objs) > 1:
                row = stack_edge_probs[idx].copy()
                row[idx] = -1.0
                best_j = int(np.argmax(row))
                if row[best_j] > 0.5:
                    stacked_on = sorted_objs[best_j].obj_id
                    z_layer = 1

            next_objects.append(
                SceneObject(
                    obj_id=obj.obj_id,
                    color_name=obj.color_name,
                    shape=obj.shape,
                    pos=pos_clamped,
                    vel=vel_arr,
                    radius=obj.radius,
                    mass=obj.mass,
                    z_layer=z_layer,
                    stacked_on=stacked_on,
                )
            )

        return SceneState(objects=next_objects, table_size=state.table_size)

    def rollout(
        self, initial_state: SceneState, actions: list[Action]
    ) -> list[SceneState]:
        """Auto-regressively simulate a sequence of actions from initial_state."""
        trajectory: list[SceneState] = []
        curr = initial_state.copy()
        for act in actions:
            curr = self.predict_step(curr, act)
            trajectory.append(curr)
        return trajectory

    def rollout_from_image(
        self, image_bgr: np.ndarray, actions: list[Action], table_size: float = 1.0
    ) -> tuple[SceneState, list[SceneState]]:
        """Detect objects from a raw BGR image and roll out candidate actions."""
        initial_state = self.detector.detect_to_scene_state(
            image_bgr, table_size=table_size
        )
        return initial_state, self.rollout(initial_state, actions)


class ActionPlanner:
    """Evaluates candidate manipulation actions via forward simulation before execution."""

    def __init__(
        self,
        simulator: ForwardSimulator,
        config: PlannerConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.simulator = simulator
        self.config = config or PlannerConfig()
        self.rng = np.random.default_rng(seed)

    def evaluate_cost(self, trajectory: list[SceneState], goal: GoalSpec) -> float:
        """Compute goal cost at the terminal state of a simulated rollout."""
        if not trajectory:
            return float("inf")
        final_state = trajectory[-1]
        cost = 0.0

        for obj_id, target_pos in goal.target_positions.items():
            obj = final_state.get_object(obj_id)
            if obj is None:
                cost += 10.0
                continue
            dist = float(np.linalg.norm(obj.pos - target_pos))
            vel_norm = float(np.linalg.norm(obj.vel))
            cost += (
                self.config.position_weight * dist
                + self.config.velocity_weight * vel_norm
            )

        for top_id, base_id in goal.desired_stacks:
            top_obj = final_state.get_object(top_id)
            base_obj = final_state.get_object(base_id)
            if top_obj is None or base_obj is None:
                cost += 5.0
                continue
            if top_obj.stacked_on != base_id:
                dist = float(np.linalg.norm(top_obj.pos - base_obj.pos))
                cost += self.config.stack_weight * (1.0 + dist)

        return cost

    def _sample_candidate_sequences(
        self, state: SceneState, goal: GoalSpec, horizon: int, num_candidates: int
    ) -> list[list[Action]]:
        sequences: list[list[Action]] = []
        if not state.objects:
            return [[Action(ActionType.NOOP) for _ in range(horizon)]]

        goal_ids = list(goal.target_positions.keys())
        all_ids = [o.obj_id for o in state.objects]

        for c_idx in range(num_candidates):
            seq: list[Action] = []
            for step in range(horizon):
                # Bias first half of candidates toward goal objects
                if goal_ids and c_idx < num_candidates // 2 and step == 0:
                    tid = int(goal_ids[c_idx % len(goal_ids)])
                    obj = state.get_object(tid) or state.objects[0]
                    target_pos = goal.target_positions[tid]
                    delta = target_pos - obj.pos
                    norm = float(np.linalg.norm(delta))
                    direction = delta / max(norm, 1e-6)
                    mag = float(self.rng.uniform(0.08, max(0.15, min(0.40, norm * 1.4))))
                    noise = self.rng.normal(0.0, 0.04, size=2).astype(np.float32)
                    vec = direction * mag + noise
                    act_type = ActionType(int(self.rng.choice([ActionType.PUSH, ActionType.GRASP])))
                else:
                    tid = int(self.rng.choice(all_ids))
                    obj = state.get_object(tid) or state.objects[0]
                    angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
                    mag = float(self.rng.uniform(0.10, 0.35))
                    vec = np.array(
                        [np.cos(angle) * mag, np.sin(angle) * mag], dtype=np.float32
                    )
                    act_type = ActionType(
                        int(self.rng.choice([ActionType.PUSH, ActionType.PULL, ActionType.GRASP]))
                    )

                seq.append(
                    Action(
                        action_type=act_type,
                        origin=(float(obj.pos[0]), float(obj.pos[1])),
                        vector=(float(vec[0]), float(vec[1])),
                        target_obj_id=obj.obj_id,
                    )
                )
            sequences.append(seq)

        return sequences

    def plan(
        self,
        state: SceneState,
        goal: GoalSpec,
        horizon: int | None = None,
        num_candidates: int | None = None,
    ) -> PlanResult:
        """Simulate candidate action sequences and return the lowest-cost plan."""
        h = horizon or self.config.horizon
        n_cand = num_candidates or self.config.num_candidates

        candidates = self._sample_candidate_sequences(state, goal, h, n_cand)
        best_cost = float("inf")
        best_actions: list[Action] = candidates[0]
        best_traj: list[SceneState] = []
        all_costs: list[float] = []

        for seq in candidates:
            traj = self.simulator.rollout(state, seq)
            cost = self.evaluate_cost(traj, goal)
            all_costs.append(cost)
            if cost < best_cost:
                best_cost = cost
                best_actions = seq
                best_traj = traj

        return PlanResult(
            best_actions=best_actions,
            best_cost=best_cost,
            predicted_trajectory=best_traj,
            all_costs=all_costs,
        )


def render_rollout_comparison(
    env: TabletopEnv,
    gt_states: list[SceneState],
    pred_states: list[SceneState],
    actions: list[Action] | None = None,
    goal_positions: dict[int, np.ndarray] | None = None,
    save_strip_path: str | Path | None = None,
    save_gif_path: str | Path | None = None,
) -> list[np.ndarray]:
    """Render side-by-side Ground Truth vs Predicted rollout frames."""
    frames: list[np.ndarray] = []
    n_steps = min(len(gt_states), len(pred_states))

    for t in range(n_steps):
        act = actions[t] if (actions is not None and t < len(actions)) else None
        gt_img = env.render(
            gt_states[t], show_velocity=True, action=act, goal_positions=goal_positions
        )
        pred_img = env.render(
            pred_states[t], show_velocity=True, action=act, goal_positions=goal_positions
        )

        cv2.putText(
            gt_img,
            f"Ground Truth (t={t})",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            pred_img,
            f"Predicted (t={t})",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (20, 90, 180),
            1,
            cv2.LINE_AA,
        )

        divider = np.full((gt_img.shape[0], 4, 3), (80, 80, 80), dtype=np.uint8)
        pair = np.concatenate([gt_img, divider, pred_img], axis=1)
        frames.append(pair)

    if save_strip_path is not None and frames:
        Path(save_strip_path).parent.mkdir(parents=True, exist_ok=True)
        strip = np.concatenate(frames[: min(5, len(frames))], axis=0)
        cv2.imwrite(str(save_strip_path), strip)

    if save_gif_path is not None and frames:
        Path(save_gif_path).parent.mkdir(parents=True, exist_ok=True)
        pil_frames = [
            Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames
        ]
        pil_frames[0].save(
            str(save_gif_path),
            save_all=True,
            append_images=pil_frames[1:],
            duration=450,
            loop=0,
        )

    return frames
