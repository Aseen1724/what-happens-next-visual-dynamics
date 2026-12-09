"""OpenCV object detection and spatial-relation scene graph encoding."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from visual_dynamics.config import PerceptionConfig
from visual_dynamics.env import (
    COLOR_NAMES,
    SHAPE_NAMES,
    SceneObject,
    SceneState,
)

NODE_FEAT_DIM: int = 2 + 2 + 1 + 1 + len(COLOR_NAMES) + len(SHAPE_NAMES)  # 16
EDGE_FEAT_DIM: int = 8

_COLOR_TO_IDX = {name: i for i, name in enumerate(COLOR_NAMES)}
_SHAPE_TO_IDX = {name: i for i, name in enumerate(SHAPE_NAMES)}

# OpenCV HSV bounds (H in [0, 179], S in [0, 255], V in [0, 255])
_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 90, 70), (8, 255, 255)), ((170, 90, 70), (179, 255, 255))],
    "orange": [((9, 100, 80), (21, 255, 255))],
    "yellow": [((22, 90, 80), (35, 255, 255))],
    "green": [((36, 60, 60), (85, 255, 255))],
    "blue": [((92, 80, 70), (130, 255, 255))],
    "purple": [((131, 60, 60), (169, 255, 255))],
}


@dataclass
class DetectedObject:
    """Object detected from a raw BGR tabletop image via OpenCV."""

    obj_id: int
    color_name: str
    shape: str
    pos: np.ndarray
    radius: float
    area_px: float
    bbox: tuple[int, int, int, int]
    circularity: float


class ObjectDetector:
    """OpenCV HSV + contour-based object detector for top-down tabletop frames."""

    def __init__(self, config: PerceptionConfig | None = None) -> None:
        self.config = config or PerceptionConfig()
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def detect(
        self, image_bgr: np.ndarray, table_size: float = 1.0
    ) -> list[DetectedObject]:
        """Detect colored geometric objects from a BGR tabletop image."""
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        detected: list[DetectedObject] = []
        next_id = 0

        for color_name in COLOR_NAMES:
            ranges = _HSV_RANGES[color_name]
            mask = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in ranges:
                mask = cv2.bitwise_or(
                    mask, cv2.inRange(hsv, np.array(lo), np.array(hi))
                )

            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < self.config.min_contour_area:
                    continue

                moments = cv2.moments(cnt)
                if moments["m00"] <= 1e-6:
                    continue

                cx_px = moments["m10"] / moments["m00"]
                cy_px = moments["m01"] / moments["m00"]
                x, y, bw, bh = cv2.boundingRect(cnt)

                perimeter = max(float(cv2.arcLength(cnt, True)), 1e-6)
                circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
                shape = self._classify_shape(cnt, bw, bh, circularity)

                norm_pos = np.array(
                    [(cx_px / w) * table_size, (cy_px / h) * table_size],
                    dtype=np.float32,
                )
                equiv_radius = float(np.sqrt(area / np.pi) / w * table_size)

                detected.append(
                    DetectedObject(
                        obj_id=next_id,
                        color_name=color_name,
                        shape=shape,
                        pos=norm_pos,
                        radius=equiv_radius,
                        area_px=area,
                        bbox=(int(x), int(y), int(bw), int(bh)),
                        circularity=circularity,
                    )
                )
                next_id += 1

        return detected

    @staticmethod
    def _classify_shape(
        cnt: np.ndarray, bw: int, bh: int, circularity: float
    ) -> str:
        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
        if len(approx) == 3:
            return "triangle"
        if circularity > 0.80:
            return "circle"
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        if aspect > 1.32:
            return "rect"
        return "square"

    def detect_to_scene_state(
        self,
        image_bgr: np.ndarray,
        prev_state: SceneState | None = None,
        dt: float = 0.1,
        table_size: float = 1.0,
    ) -> SceneState:
        """Convert detected objects into a SceneState, estimating velocity if prev_state is given."""
        detections = self.detect(image_bgr, table_size=table_size)
        prev_by_color: dict[str, SceneObject] = {}
        if prev_state is not None:
            for obj in prev_state.objects:
                prev_by_color[obj.color_name] = obj

        scene_objects: list[SceneObject] = []
        for det in detections:
            vel = np.zeros(2, dtype=np.float32)
            obj_id = det.obj_id
            if det.color_name in prev_by_color:
                prev_obj = prev_by_color[det.color_name]
                vel = ((det.pos - prev_obj.pos) / max(dt, 1e-4)).astype(np.float32)
                obj_id = prev_obj.obj_id

            scene_objects.append(
                SceneObject(
                    obj_id=obj_id,
                    color_name=det.color_name,
                    shape=det.shape,
                    pos=det.pos,
                    vel=vel,
                    radius=det.radius,
                    mass=float(np.pi * det.radius * det.radius * 100.0),
                    z_layer=0,
                    stacked_on=None,
                )
            )
        return SceneState(objects=scene_objects, table_size=table_size)


@dataclass
class SceneGraph:
    """Tensor representation of a scene's objects and pairwise spatial relations."""

    node_features: torch.Tensor  # (N, NODE_FEAT_DIM)
    edge_features: torch.Tensor  # (N, N, EDGE_FEAT_DIM)
    adjacency: torch.Tensor  # (N, N)
    stack_matrix: torch.Tensor  # (N, N)
    obj_ids: list[int]


class SceneGraphEncoder:
    """Encodes a SceneState into node and pairwise spatial-relation edge tensors."""

    def __init__(self, config: PerceptionConfig | None = None) -> None:
        self.config = config or PerceptionConfig()

    def encode(self, state: SceneState) -> SceneGraph:
        """Build a spatial-relation graph from a SceneState."""
        objs = sorted(state.objects, key=lambda o: o.obj_id)
        n = len(objs)
        if n == 0:
            return SceneGraph(
                node_features=torch.zeros((0, NODE_FEAT_DIM), dtype=torch.float32),
                edge_features=torch.zeros((0, 0, EDGE_FEAT_DIM), dtype=torch.float32),
                adjacency=torch.zeros((0, 0), dtype=torch.float32),
                stack_matrix=torch.zeros((0, 0), dtype=torch.float32),
                obj_ids=[],
            )

        node_feats = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
        for i, obj in enumerate(objs):
            node_feats[i, 0:2] = obj.pos / state.table_size
            node_feats[i, 2:4] = obj.vel
            node_feats[i, 4] = obj.radius / state.table_size
            node_feats[i, 5] = float(obj.z_layer > 0)
            c_idx = _COLOR_TO_IDX.get(obj.color_name, 0)
            s_idx = _SHAPE_TO_IDX.get(obj.shape, 0)
            node_feats[i, 6 + c_idx] = 1.0
            node_feats[i, 6 + len(COLOR_NAMES) + s_idx] = 1.0

        edge_feats = np.zeros((n, n, EDGE_FEAT_DIM), dtype=np.float32)
        adjacency = np.zeros((n, n), dtype=np.float32)
        stack_matrix = np.zeros((n, n), dtype=np.float32)

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                oi, oj = objs[i], objs[j]
                rel = (oj.pos - oi.pos) / state.table_size
                dist = float(np.linalg.norm(rel))
                eps = 1e-6
                cos_sin = rel / (dist + eps)
                contact = float(
                    dist <= (oi.radius + oj.radius) / state.table_size + self.config.contact_margin
                )
                is_stacked_on = float(oi.stacked_on == oj.obj_id)
                supports = float(oj.stacked_on == oi.obj_id)

                edge_feats[i, j, 0:2] = rel
                edge_feats[i, j, 2] = dist
                edge_feats[i, j, 3:5] = cos_sin
                edge_feats[i, j, 5] = contact
                edge_feats[i, j, 6] = is_stacked_on
                edge_feats[i, j, 7] = supports

                adjacency[i, j] = contact
                stack_matrix[i, j] = is_stacked_on

        return SceneGraph(
            node_features=torch.from_numpy(node_feats),
            edge_features=torch.from_numpy(edge_feats),
            adjacency=torch.from_numpy(adjacency),
            stack_matrix=torch.from_numpy(stack_matrix),
            obj_ids=[o.obj_id for o in objs],
        )

    def encode_batch(
        self, states: list[SceneState], max_objects: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Pad and stack multiple SceneStates into a batched tensor dictionary."""
        graphs = [self.encode(s) for s in states]
        batch_size = len(graphs)
        max_n = max_objects or max((g.node_features.shape[0] for g in graphs), default=1)
        max_n = max(1, max_n)

        node_batch = torch.zeros((batch_size, max_n, NODE_FEAT_DIM), dtype=torch.float32)
        edge_batch = torch.zeros(
            (batch_size, max_n, max_n, EDGE_FEAT_DIM), dtype=torch.float32
        )
        adj_batch = torch.zeros((batch_size, max_n, max_n), dtype=torch.float32)
        stack_batch = torch.zeros((batch_size, max_n, max_n), dtype=torch.float32)
        mask_batch = torch.zeros((batch_size, max_n), dtype=torch.float32)

        for b, g in enumerate(graphs):
            n = g.node_features.shape[0]
            if n == 0:
                continue
            node_batch[b, :n] = g.node_features
            edge_batch[b, :n, :n] = g.edge_features
            adj_batch[b, :n, :n] = g.adjacency
            stack_batch[b, :n, :n] = g.stack_matrix
            mask_batch[b, :n] = 1.0

        return {
            "node_features": node_batch,
            "edge_features": edge_batch,
            "adjacency": adj_batch,
            "stack_matrix": stack_batch,
            "node_mask": mask_batch,
        }
