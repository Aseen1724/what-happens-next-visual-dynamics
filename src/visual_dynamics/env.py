"""Synthetic 2D top-down tabletop physics & manipulation environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import cv2
import numpy as np

from visual_dynamics.config import EnvConfig

COLOR_NAMES: tuple[str, ...] = ("red", "blue", "green", "yellow", "purple", "orange")
SHAPE_NAMES: tuple[str, ...] = ("circle", "square", "triangle", "rect")

# High-saturation BGR colors tuned for unambiguous HSV segmentation in OpenCV.
COLOR_BGR: dict[str, tuple[int, int, int]] = {
    "red": (40, 40, 230),
    "blue": (230, 90, 30),
    "green": (50, 205, 50),
    "yellow": (30, 225, 240),
    "purple": (210, 50, 180),
    "orange": (25, 135, 245),
}


class ActionType(IntEnum):
    """Supported manipulation primitives on the tabletop."""

    PUSH = 0
    PULL = 1
    STACK = 2
    GRASP = 3
    NOOP = 4


@dataclass
class Action:
    """Parameterized manipulation action in normalized tabletop coordinates."""

    action_type: ActionType
    origin: tuple[float, float] = (0.5, 0.5)
    vector: tuple[float, float] = (0.0, 0.0)
    target_obj_id: int | None = None

    def to_array(self) -> np.ndarray:
        """Encode action as a 9-D float32 vector: [one_hot(5), origin(2), vector(2)]."""
        one_hot = np.zeros(len(ActionType), dtype=np.float32)
        one_hot[int(self.action_type)] = 1.0
        coords = np.array(
            [self.origin[0], self.origin[1], self.vector[0], self.vector[1]],
            dtype=np.float32,
        )
        return np.concatenate([one_hot, coords], axis=0)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> Action:
        action_idx = int(np.argmax(arr[: len(ActionType)]))
        return cls(
            action_type=ActionType(action_idx),
            origin=(float(arr[5]), float(arr[6])),
            vector=(float(arr[7]), float(arr[8])),
        )


@dataclass
class SceneObject:
    """State of a single tabletop object."""

    obj_id: int
    color_name: str
    shape: str
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    mass: float = 1.0
    z_layer: int = 0
    stacked_on: int | None = None

    def copy(self) -> SceneObject:
        return SceneObject(
            obj_id=self.obj_id,
            color_name=self.color_name,
            shape=self.shape,
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            radius=float(self.radius),
            mass=float(self.mass),
            z_layer=int(self.z_layer),
            stacked_on=self.stacked_on,
        )


@dataclass
class SceneState:
    """Full snapshot of all objects on the tabletop."""

    objects: list[SceneObject] = field(default_factory=list)
    table_size: float = 1.0

    def copy(self) -> SceneState:
        return SceneState(
            objects=[obj.copy() for obj in self.objects],
            table_size=self.table_size,
        )

    def get_object(self, obj_id: int) -> SceneObject | None:
        for obj in self.objects:
            if obj.obj_id == obj_id:
                return obj
        return None


@dataclass
class Transition:
    """Single-step environment transition for dataset generation."""

    frame_t: np.ndarray
    state_t: SceneState
    action: Action
    frame_t1: np.ndarray
    state_t1: SceneState


class TabletopEnv:
    """Synthetic 2D tabletop physics & manipulation environment."""

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config = config or EnvConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.state = SceneState(table_size=self.config.table_size)

    def reset(
        self,
        num_objects: int | None = None,
        seed: int | None = None,
    ) -> SceneState:
        """Reset the tabletop with non-overlapping objects."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if num_objects is None:
            num_objects = int(
                self.rng.integers(self.config.min_objects, self.config.max_objects + 1)
            )
        num_objects = max(1, min(num_objects, len(COLOR_NAMES)))

        chosen_colors = self.rng.choice(COLOR_NAMES, size=num_objects, replace=False)
        objects: list[SceneObject] = []
        margin = 0.12

        for idx in range(num_objects):
            radius = float(self.rng.uniform(0.048, 0.068))
            shape = str(self.rng.choice(SHAPE_NAMES))
            pos = self._sample_non_overlapping_pos(objects, radius, margin)
            objects.append(
                SceneObject(
                    obj_id=idx,
                    color_name=str(chosen_colors[idx]),
                    shape=shape,
                    pos=pos,
                    vel=np.zeros(2, dtype=np.float32),
                    radius=radius,
                    mass=float(np.pi * radius * radius * 100.0),
                    z_layer=0,
                    stacked_on=None,
                )
            )

        self.state = SceneState(objects=objects, table_size=self.config.table_size)
        return self.state.copy()

    def set_state(self, state: SceneState) -> None:
        """Load a specific SceneState into the environment."""
        self.state = state.copy()

    def _sample_non_overlapping_pos(
        self,
        existing: list[SceneObject],
        radius: float,
        margin: float,
    ) -> np.ndarray:
        hi = self.config.table_size - margin
        for _ in range(200):
            candidate = self.rng.uniform(margin, hi, size=2).astype(np.float32)
            if all(
                np.linalg.norm(candidate - obj.pos) >= (radius + obj.radius + 0.03)
                for obj in existing
            ):
                return candidate
        return self.rng.uniform(margin, hi, size=2).astype(np.float32)

    def _find_nearest_object(
        self,
        point: tuple[float, float],
        exclude_id: int | None = None,
        max_dist: float = 0.25,
    ) -> SceneObject | None:
        pt = np.array(point, dtype=np.float32)
        best_obj: SceneObject | None = None
        best_dist = max_dist
        for obj in self.state.objects:
            if exclude_id is not None and obj.obj_id == exclude_id:
                continue
            d = float(np.linalg.norm(obj.pos - pt))
            if d < best_dist:
                best_dist = d
                best_obj = obj
        return best_obj

    def step(self, action: Action) -> SceneState:
        """Apply a manipulation action and advance 2D tabletop physics."""
        target = (
            self.state.get_object(action.target_obj_id)
            if action.target_obj_id is not None
            else self._find_nearest_object(action.origin)
        )

        vec = np.array(action.vector, dtype=np.float32)

        if target is not None and action.action_type != ActionType.NOOP:
            if action.action_type == ActionType.PUSH:
                # Unstack if pushed, apply impulse in vector direction
                self._unstack_dependents(target.obj_id)
                target.z_layer = 0
                target.stacked_on = None
                target.vel = target.vel + vec * 1.4
            elif action.action_type == ActionType.PULL:
                self._unstack_dependents(target.obj_id)
                target.z_layer = 0
                target.stacked_on = None
                target.vel = target.vel + vec * 1.2
            elif action.action_type == ActionType.GRASP:
                self._unstack_dependents(target.obj_id)
                target.z_layer = 0
                target.stacked_on = None
                new_pos = target.pos + vec
                margin = target.radius + 0.02
                target.pos = np.clip(
                    new_pos, margin, self.config.table_size - margin
                ).astype(np.float32)
                target.vel = (vec * 0.25).astype(np.float32)
            elif action.action_type == ActionType.STACK:
                dest_pt = (action.origin[0] + vec[0], action.origin[1] + vec[1])
                base = self._find_nearest_object(
                    dest_pt, exclude_id=target.obj_id, max_dist=0.35
                )
                if base is not None:
                    self._unstack_dependents(target.obj_id)
                    target.pos = base.pos.copy()
                    target.vel = np.zeros(2, dtype=np.float32)
                    target.z_layer = base.z_layer + 1
                    target.stacked_on = base.obj_id

        self._simulate_physics()
        return self.state.copy()

    def _unstack_dependents(self, base_id: int) -> None:
        for obj in self.state.objects:
            if obj.stacked_on == base_id:
                obj.stacked_on = None
                obj.z_layer = 0
                obj.vel = obj.vel + self.rng.uniform(-0.04, 0.04, size=2).astype(
                    np.float32
                )

    def _simulate_physics(self) -> None:
        substeps = max(1, self.config.substeps)
        sub_dt = self.config.dt / substeps
        friction_decay = float(np.exp(-self.config.friction * sub_dt * 6.0))
        table_size = self.config.table_size

        for _ in range(substeps):
            # Integrate base-layer objects (z_layer == 0)
            for obj in self.state.objects:
                if obj.stacked_on is not None:
                    continue
                obj.pos = (obj.pos + obj.vel * sub_dt).astype(np.float32)
                obj.vel = (obj.vel * friction_decay).astype(np.float32)

                # Wall collisions
                for axis in (0, 1):
                    lo = obj.radius + 0.015
                    hi = table_size - obj.radius - 0.015
                    if obj.pos[axis] < lo:
                        obj.pos[axis] = lo
                        obj.vel[axis] = abs(obj.vel[axis]) * self.config.restitution
                    elif obj.pos[axis] > hi:
                        obj.pos[axis] = hi
                        obj.vel[axis] = -abs(obj.vel[axis]) * self.config.restitution

            # Pairwise elastic/inelastic collisions on same z_layer
            objs = self.state.objects
            n = len(objs)
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = objs[i], objs[j]
                    if a.z_layer != b.z_layer or a.stacked_on is not None or b.stacked_on is not None:
                        continue
                    delta = b.pos - a.pos
                    dist = float(np.linalg.norm(delta))
                    min_dist = a.radius + b.radius
                    if dist < min_dist:
                        normal = (
                            delta / dist
                            if dist > 1e-6
                            else np.array([1.0, 0.0], dtype=np.float32)
                        )
                        overlap = min_dist - dist
                        inv_m1 = 1.0 / max(a.mass, 1e-4)
                        inv_m2 = 1.0 / max(b.mass, 1e-4)
                        inv_sum = inv_m1 + inv_m2

                        a.pos = (a.pos - normal * overlap * (inv_m1 / inv_sum)).astype(
                            np.float32
                        )
                        b.pos = (b.pos + normal * overlap * (inv_m2 / inv_sum)).astype(
                            np.float32
                        )

                        rel_vel = b.vel - a.vel
                        vel_along_normal = float(np.dot(rel_vel, normal))
                        if vel_along_normal < 0.0:
                            j_imp = -(1.0 + self.config.restitution) * vel_along_normal
                            j_imp /= inv_sum
                            impulse = j_imp * normal
                            a.vel = (a.vel - impulse * inv_m1).astype(np.float32)
                            b.vel = (b.vel + impulse * inv_m2).astype(np.float32)

            # Sync stacked objects to their supporting object
            for obj in sorted(self.state.objects, key=lambda o: o.z_layer):
                if obj.stacked_on is not None:
                    base = self.state.get_object(obj.stacked_on)
                    if base is not None:
                        obj.pos = base.pos.copy()
                        obj.vel = base.vel.copy()

        # Zero out negligible residual velocities
        for obj in self.state.objects:
            if float(np.linalg.norm(obj.vel)) < 1e-3:
                obj.vel = np.zeros(2, dtype=np.float32)

    def sample_random_action(self) -> Action:
        """Sample a meaningful random manipulation action targeting an object."""
        if not self.state.objects:
            return Action(ActionType.NOOP)

        target = self.state.objects[int(self.rng.integers(0, len(self.state.objects)))]
        # Favor push/pull/grasp/stack over noop
        action_type = ActionType(int(self.rng.choice([0, 0, 1, 2, 3])))

        if action_type == ActionType.STACK and len(self.state.objects) >= 2:
            others = [o for o in self.state.objects if o.obj_id != target.obj_id]
            base = others[int(self.rng.integers(0, len(others)))]
            vec = (base.pos - target.pos).astype(np.float32)
        else:
            angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
            mag = float(self.rng.uniform(0.12, 0.35))
            vec = np.array([np.cos(angle) * mag, np.sin(angle) * mag], dtype=np.float32)

        return Action(
            action_type=action_type,
            origin=(float(target.pos[0]), float(target.pos[1])),
            vector=(float(vec[0]), float(vec[1])),
            target_obj_id=target.obj_id,
        )

    def render(
        self,
        state: SceneState | None = None,
        show_velocity: bool = False,
        action: Action | None = None,
        goal_positions: dict[int, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Render a top-down BGR tabletop image using OpenCV."""
        scene = state or self.state
        w, h = self.config.image_width, self.config.image_height
        canvas = np.full((h, w, 3), (242, 240, 236), dtype=np.uint8)

        # Subtle tabletop grid
        step = max(16, w // 8)
        for g in range(step, w, step):
            cv2.line(canvas, (g, 0), (g, h), (225, 222, 216), 1)
            cv2.line(canvas, (0, g), (w, g), (225, 222, 216), 1)

        # Table border
        cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), (180, 175, 168), 2)

        # Optional goal markers
        if goal_positions:
            for obj_id, gpos in goal_positions.items():
                gx = int(np.clip(gpos[0] / scene.table_size, 0.0, 1.0) * w)
                gy = int(np.clip(gpos[1] / scene.table_size, 0.0, 1.0) * h)
                cv2.circle(canvas, (gx, gy), 10, (70, 180, 70), 2)
                cv2.drawMarker(
                    canvas, (gx, gy), (40, 140, 40), cv2.MARKER_CROSS, 10, 2
                )

        # Draw objects sorted by z_layer so stacked objects render on top
        for obj in sorted(scene.objects, key=lambda o: o.z_layer):
            cx = int(np.clip(obj.pos[0] / scene.table_size, 0.0, 1.0) * w)
            cy = int(np.clip(obj.pos[1] / scene.table_size, 0.0, 1.0) * h)
            scale = 0.78 if obj.z_layer > 0 else 1.0
            rad_px = max(6, int((obj.radius / scene.table_size) * w * scale))
            color = COLOR_BGR.get(obj.color_name, (120, 120, 120))

            # Subtle shadow for stacked objects
            if obj.z_layer > 0:
                cv2.circle(canvas, (cx + 3, cy + 3), rad_px, (150, 150, 150), -1)

            self._draw_shape(canvas, obj.shape, cx, cy, rad_px, color)

            if show_velocity and float(np.linalg.norm(obj.vel)) > 0.02:
                vx_px = int(cx + obj.vel[0] * w * 0.25)
                vy_px = int(cy + obj.vel[1] * h * 0.25)
                cv2.arrowedLine(
                    canvas, (cx, cy), (vx_px, vy_px), (30, 30, 30), 2, tipLength=0.3
                )

        if action is not None and action.action_type != ActionType.NOOP:
            ax = int(np.clip(action.origin[0] / scene.table_size, 0.0, 1.0) * w)
            ay = int(np.clip(action.origin[1] / scene.table_size, 0.0, 1.0) * h)
            tx = int(
                np.clip(
                    (action.origin[0] + action.vector[0]) / scene.table_size, 0.0, 1.0
                )
                * w
            )
            ty = int(
                np.clip(
                    (action.origin[1] + action.vector[1]) / scene.table_size, 0.0, 1.0
                )
                * h
            )
            cv2.arrowedLine(
                canvas, (ax, ay), (tx, ty), (20, 20, 20), 2, tipLength=0.25
            )

        return canvas

    @staticmethod
    def _draw_shape(
        canvas: np.ndarray,
        shape: str,
        cx: int,
        cy: int,
        rad_px: int,
        color: tuple[int, int, int],
    ) -> None:
        outline = (35, 35, 35)
        if shape == "circle":
            cv2.circle(canvas, (cx, cy), rad_px, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), rad_px, outline, 1, lineType=cv2.LINE_AA)
        elif shape == "square":
            cv2.rectangle(
                canvas,
                (cx - rad_px, cy - rad_px),
                (cx + rad_px, cy + rad_px),
                color,
                -1,
            )
            cv2.rectangle(
                canvas,
                (cx - rad_px, cy - rad_px),
                (cx + rad_px, cy + rad_px),
                outline,
                1,
            )
        elif shape == "rect":
            rx = int(rad_px * 1.18)
            ry = max(4, int(rad_px * 0.72))
            cv2.rectangle(canvas, (cx - rx, cy - ry), (cx + rx, cy + ry), color, -1)
            cv2.rectangle(canvas, (cx - rx, cy - ry), (cx + rx, cy + ry), outline, 1)
        elif shape == "triangle":
            pts = np.array(
                [
                    [cx, cy - rad_px],
                    [cx - rad_px, cy + rad_px],
                    [cx + rad_px, cy + rad_px],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [pts], color, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [pts], True, outline, 1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(canvas, (cx, cy), rad_px, color, -1)

    def generate_dataset(
        self,
        num_episodes: int,
        steps_per_episode: int,
        seed: int | None = None,
    ) -> list[Transition]:
        """Generate a synthetic dataset of tabletop interaction transitions."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        transitions: list[Transition] = []
        for _ in range(num_episodes):
            state_t = self.reset()
            for _ in range(steps_per_episode):
                frame_t = self.render(state_t)
                action = self.sample_random_action()
                state_t1 = self.step(action)
                frame_t1 = self.render(state_t1)
                transitions.append(
                    Transition(
                        frame_t=frame_t,
                        state_t=state_t,
                        action=action,
                        frame_t1=frame_t1,
                        state_t1=state_t1,
                    )
                )
                state_t = state_t1
        return transitions
