# What Happens Next? Predicting Object Interactions in Visual Environments

An action-conditioned visual dynamics pipeline in **Python**, **PyTorch**, and **OpenCV** for detecting tabletop scene objects, encoding spatial relation graphs, predicting post-interaction state transitions, and planning manipulation actions via forward simulation before physical execution.

---

## Overview

Robots and embodied agents operating in cluttered environments must reason about how candidate actions (`push`, `pull`, `grasp`, `stack`) alter object positions, velocities, and inter-object contacts. This repository implements an end-to-end visual dynamics system:

1. **Synthetic Tabletop Physics & Manipulation Environment (`TabletopEnv`)**: Top-down 2D rigid-body simulator with OpenCV rendering, multi-object collisions, friction damping, wall bounces, and stacking/grasping primitives.
2. **Visual Perception & Spatial Scene Graph Encoder (`ObjectDetector`, `SceneGraphEncoder`)**: OpenCV HSV color-segmentation and contour geometry classifier that extracts objects from raw RGB/BGR frames and constructs a relational graph encoding pairwise offsets, distances, contact/adjacency flags, and stacking relations.
3. **Action-Conditioned Graph Dynamics Model (`VisualDynamicsNet`)**: A PyTorch message-passing Graph Neural Network that conditions each object on its spatial proximity to the candidate action origin/destination and predicts post-interaction position/velocity deltas and relation transitions.
4. **Forward Simulator & Action Planner (`ForwardSimulator`, `ActionPlanner`)**: Auto-regressively rolls out candidate action sequences in imagination, scores predicted terminal states against a `GoalSpec`, and selects the optimal action before execution.

---

## Architecture

```mermaid
flowchart LR
    A[Tabletop RGB/BGR Frame] --> B[OpenCV ObjectDetector]
    B --> C[SceneGraphEncoder]
    D[Candidate Action] --> E[Action Conditioning]
    C --> F[VisualDynamicsNet<br/>Relational Message Passing]
    E --> F
    F --> G[Predicted Next State<br/>pos, vel, contact, stack]
    G --> H[ForwardSimulator<br/>Multi-Step Rollout]
    H --> I[ActionPlanner<br/>Goal Cost Evaluation]
    I --> J[Selected Manipulation Action]
```

---

## Methodology

- **Node Representation (`16-D`)**: Normalized 2D position $(x, y)$, velocity $(v_x, v_y)$, normalized radius $r$, stacking indicator, color one-hot (`6`), and shape one-hot (`4`).
- **Edge Representation (`8-D`)**: Relative displacement $(\Delta x, \Delta y)$, Euclidean distance $d$, unit direction $(\cos\theta, \sin\theta)$, contact/adjacency flag, `is_stacked_on` flag, and `supports` flag.
- **Action Conditioning**: Each action is encoded as a `9-D` vector (`5` action-type one-hot + `2` origin + `2` displacement vector) augmented per node with relative offsets and distances to both the action origin and destination.
- **Multi-Task Training Objective**: Masked Smooth-L1 loss on object positions and velocities combined with binary cross-entropy loss on node stacking, pairwise contact, and pairwise stacking transitions.

---

## Repository Structure

```text
what-happens-next-visual-dynamics/
├── configs/
│   └── default.yaml              # Environment, perception, model, training, and planner config
├── scripts/
│   ├── train.py                  # Synthetic dataset generation & VisualDynamicsNet training
│   └── demo.py                   # Rollout evaluation, planning demo, and visual GIF/strip export
├── src/
│   └── visual_dynamics/
│       ├── __init__.py
│       ├── config.py             # Dataclass configs & YAML loader
│       ├── env.py                # 2D tabletop physics & OpenCV renderer
│       ├── perception.py         # OpenCV ObjectDetector & SceneGraphEncoder
│       ├── model.py              # PyTorch Relational VisualDynamicsNet
│       └── simulator.py          # ForwardSimulator, ActionPlanner, & rollout visualization
├── tests/
│   ├── test_env.py
│   ├── test_perception.py
│   ├── test_model.py
│   └── test_simulator_planner.py
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Setup & Installation

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

---

## Quickstart

### 1. Run Unit Tests

```bash
pytest
```

### 2. Train the Visual Dynamics Model

```bash
python scripts/train.py --config configs/default.yaml
```

For a fast smoke run:

```bash
python scripts/train.py --episodes 40 --epochs 5
```

### 3. Evaluate & Run Forward-Simulation Planning Demo

```bash
python scripts/demo.py --config configs/default.yaml
```

This evaluates 1-step and multi-step rollout RMSE, OpenCV object detection rate, and `ActionPlanner` goal-reaching performance, saving:
- `outputs/rollout_comparison.png` (side-by-side Ground Truth vs. Predicted strip)
- `outputs/rollout.gif` (animated rollout comparison)
- `outputs/metrics.json` (evaluation & planning metrics)

---

## License

MIT License — Copyright (c) 2026 Bokka Aseen. See [LICENSE](LICENSE).
