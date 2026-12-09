"""Configuration dataclasses and YAML loader for Visual Dynamics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    """Configuration for the synthetic 2D tabletop physics environment."""

    image_width: int = 256
    image_height: int = 256
    table_size: float = 1.0
    min_objects: int = 3
    max_objects: int = 6
    friction: float = 0.35
    restitution: float = 0.75
    substeps: int = 5
    dt: float = 0.1
    seed: int = 42


@dataclass
class PerceptionConfig:
    """Configuration for OpenCV object detection and scene graph encoding."""

    min_contour_area: float = 80.0
    contact_margin: float = 0.035


@dataclass
class ModelConfig:
    """Configuration for the graph-based action-conditioned dynamics network."""

    node_hidden_dim: int = 128
    edge_hidden_dim: int = 128
    num_message_passing_steps: int = 3
    dropout: float = 0.1


@dataclass
class TrainConfig:
    """Configuration for dataset generation and model training."""

    num_episodes: int = 300
    steps_per_episode: int = 12
    batch_size: int = 32
    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.15
    checkpoint_path: str = "checkpoints/dynamics_model.pt"
    seed: int = 42


@dataclass
class PlannerConfig:
    """Configuration for action-conditioned forward simulation and planning."""

    horizon: int = 3
    num_candidates: int = 48
    position_weight: float = 1.0
    velocity_weight: float = 0.15
    stack_weight: float = 0.5


@dataclass
class ProjectConfig:
    """Top-level configuration aggregating all sub-configs."""

    env: EnvConfig = field(default_factory=EnvConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectConfig:
        return cls(
            env=EnvConfig(**data.get("env", {})),
            perception=PerceptionConfig(**data.get("perception", {})),
            model=ModelConfig(**data.get("model", {})),
            train=TrainConfig(**data.get("train", {})),
            planner=PlannerConfig(**data.get("planner", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ProjectConfig:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    def save_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
