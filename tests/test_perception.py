"""Tests for OpenCV object detection and spatial-relation scene graph encoding."""

from __future__ import annotations

import numpy as np

from visual_dynamics.config import EnvConfig, PerceptionConfig
from visual_dynamics.env import SceneObject, SceneState, TabletopEnv
from visual_dynamics.perception import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    ObjectDetector,
    SceneGraphEncoder,
)


def test_opencv_object_detector_finds_rendered_objects():
    env = TabletopEnv(EnvConfig(image_width=256, image_height=256, seed=5))
    objs = [
        SceneObject(
            obj_id=0,
            color_name="red",
            shape="circle",
            pos=np.array([0.25, 0.30], dtype=np.float32),
            vel=np.zeros(2, dtype=np.float32),
            radius=0.06,
        ),
        SceneObject(
            obj_id=1,
            color_name="blue",
            shape="square",
            pos=np.array([0.70, 0.35], dtype=np.float32),
            vel=np.zeros(2, dtype=np.float32),
            radius=0.06,
        ),
        SceneObject(
            obj_id=2,
            color_name="green",
            shape="triangle",
            pos=np.array([0.45, 0.75], dtype=np.float32),
            vel=np.zeros(2, dtype=np.float32),
            radius=0.06,
        ),
    ]
    state = SceneState(objects=objs)
    frame = env.render(state)

    detector = ObjectDetector(PerceptionConfig(min_contour_area=50.0))
    detected = detector.detect(frame)

    detected_colors = {d.color_name for d in detected}
    assert detected_colors == {"red", "blue", "green"}

    by_color = {d.color_name: d for d in detected}
    assert np.linalg.norm(by_color["red"].pos - np.array([0.25, 0.30])) < 0.03
    assert np.linalg.norm(by_color["blue"].pos - np.array([0.70, 0.35])) < 0.03


def test_scene_graph_encoder_relations_and_batching():
    encoder = SceneGraphEncoder(PerceptionConfig(contact_margin=0.03))
    objs = [
        SceneObject(
            obj_id=0,
            color_name="red",
            shape="circle",
            pos=np.array([0.40, 0.50], dtype=np.float32),
            vel=np.zeros(2, dtype=np.float32),
            radius=0.06,
            z_layer=1,
            stacked_on=1,
        ),
        SceneObject(
            obj_id=1,
            color_name="blue",
            shape="square",
            pos=np.array([0.40, 0.50], dtype=np.float32),
            vel=np.zeros(2, dtype=np.float32),
            radius=0.06,
            z_layer=0,
            stacked_on=None,
        ),
        SceneObject(
            obj_id=2,
            color_name="yellow",
            shape="rect",
            pos=np.array([0.85, 0.85], dtype=np.float32),
            vel=np.zeros(2, dtype=np.float32),
            radius=0.05,
        ),
    ]
    state = SceneState(objects=objs)
    graph = encoder.encode(state)

    assert graph.node_features.shape == (3, NODE_FEAT_DIM)
    assert graph.edge_features.shape == (3, 3, EDGE_FEAT_DIM)
    assert graph.adjacency[0, 1].item() == 1.0
    assert graph.adjacency[0, 2].item() == 0.0
    assert graph.stack_matrix[0, 1].item() == 1.0
    assert graph.edge_features[1, 0, 7].item() == 1.0  # obj 1 supports obj 0

    batch = encoder.encode_batch([state, SceneState(objects=objs[:2])], max_objects=4)
    assert batch["node_features"].shape == (2, 4, NODE_FEAT_DIM)
    assert batch["edge_features"].shape == (2, 4, 4, EDGE_FEAT_DIM)
    assert batch["node_mask"].sum().item() == 5.0
