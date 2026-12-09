"""Training script for the action-conditioned VisualDynamicsNet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from visual_dynamics.config import ProjectConfig
from visual_dynamics.env import TabletopEnv, Transition
from visual_dynamics.model import (
    VisualDynamicsNet,
    compute_dynamics_loss,
    save_checkpoint,
)
from visual_dynamics.perception import SceneGraphEncoder


class TransitionDataset(Dataset):
    """PyTorch Dataset wrapping encoded tabletop interaction transitions."""

    def __init__(
        self,
        transitions: list[Transition],
        encoder: SceneGraphEncoder,
        max_objects: int,
    ) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []
        states_t = [tr.state_t for tr in transitions]
        states_t1 = [tr.state_t1 for tr in transitions]

        batch_t = encoder.encode_batch(states_t, max_objects=max_objects)
        batch_t1 = encoder.encode_batch(states_t1, max_objects=max_objects)
        actions = torch.stack(
            [torch.from_numpy(tr.action.to_array()) for tr in transitions], dim=0
        )

        for i in range(len(transitions)):
            self.samples.append(
                {
                    "node_t": batch_t["node_features"][i],
                    "edge_t": batch_t["edge_features"][i],
                    "mask": batch_t["node_mask"][i],
                    "action": actions[i],
                    "node_t1": batch_t1["node_features"][i],
                    "adj_t1": batch_t1["adjacency"][i],
                    "stack_t1": batch_t1["stack_matrix"][i],
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(cfg: ProjectConfig) -> dict[str, list[float]]:
    """Generate synthetic transitions, train VisualDynamicsNet, and save checkpoint."""
    set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = TabletopEnv(cfg.env)
    encoder = SceneGraphEncoder(cfg.perception)

    print(
        f"Generating {cfg.train.num_episodes} episodes "
        f"x {cfg.train.steps_per_episode} steps..."
    )
    transitions = env.generate_dataset(
        num_episodes=cfg.train.num_episodes,
        steps_per_episode=cfg.train.steps_per_episode,
        seed=cfg.train.seed,
    )

    rng = np.random.default_rng(cfg.train.seed)
    indices = rng.permutation(len(transitions))
    val_count = max(1, int(len(transitions) * cfg.train.val_split))
    val_idx = indices[:val_count]
    train_idx = indices[val_count:]

    train_trs = [transitions[int(i)] for i in train_idx]
    val_trs = [transitions[int(i)] for i in val_idx]

    train_ds = TransitionDataset(train_trs, encoder, max_objects=cfg.env.max_objects)
    val_ds = TransitionDataset(val_trs, encoder, max_objects=cfg.env.max_objects)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.train.batch_size, shuffle=False, drop_last=False
    )

    model = VisualDynamicsNet(cfg.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.train.epochs)
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_pos_mae": [],
    }
    best_val_loss = float("inf")

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                batch["node_t"].to(device),
                batch["edge_t"].to(device),
                batch["action"].to(device),
                batch["mask"].to(device),
            )
            loss, _ = compute_dynamics_loss(
                out,
                batch["node_t1"].to(device),
                batch["adj_t1"].to(device),
                batch["stack_t1"].to(device),
                batch["mask"].to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        val_losses: list[float] = []
        val_maes: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    batch["node_t"].to(device),
                    batch["edge_t"].to(device),
                    batch["action"].to(device),
                    batch["mask"].to(device),
                )
                _, metrics = compute_dynamics_loss(
                    out,
                    batch["node_t1"].to(device),
                    batch["adj_t1"].to(device),
                    batch["stack_t1"].to(device),
                    batch["mask"].to(device),
                )
                val_losses.append(metrics["loss"])
                val_maes.append(metrics["pos_mae"])

        mean_train = float(np.mean(train_losses))
        mean_val = float(np.mean(val_losses))
        mean_mae = float(np.mean(val_maes))
        history["train_loss"].append(mean_train)
        history["val_loss"].append(mean_val)
        history["val_pos_mae"].append(mean_mae)

        print(
            f"Epoch {epoch:02d}/{cfg.train.epochs:02d} | "
            f"train_loss={mean_train:.4f} | val_loss={mean_val:.4f} | "
            f"val_pos_mae={mean_mae:.4f}"
        )

        if mean_val < best_val_loss:
            best_val_loss = mean_val
            save_checkpoint(
                model,
                cfg.train.checkpoint_path,
                extra={"epoch": epoch, "val_loss": mean_val, "val_pos_mae": mean_mae},
            )

    history_path = Path(cfg.train.checkpoint_path).with_suffix(".history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved best checkpoint to {cfg.train.checkpoint_path}")
    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VisualDynamicsNet.")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to YAML config."
    )
    parser.add_argument("--episodes", type=int, default=None, help="Override episodes.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Override checkpoint path."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig.from_yaml(args.config)
    if args.episodes is not None:
        cfg.train.num_episodes = args.episodes
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.checkpoint is not None:
        cfg.train.checkpoint_path = args.checkpoint
    train(cfg)


if __name__ == "__main__":
    main()
