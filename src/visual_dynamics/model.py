"""PyTorch action-conditioned graph-based visual dynamics model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from visual_dynamics.config import ModelConfig
from visual_dynamics.perception import EDGE_FEAT_DIM, NODE_FEAT_DIM

ACTION_DIM: int = 9  # 5 one-hot action type + 2 origin + 2 vector
ACTION_COND_DIM: int = ACTION_DIM + 6  # + rel_origin(2), dist_origin(1), rel_dest(2), dist_dest(1)


def _build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    dropout: float = 0.0,
    layer_norm: bool = True,
) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim)]
    if layer_norm:
        layers.append(nn.LayerNorm(hidden_dim))
    layers.append(nn.SiLU())
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class RelationalMessagePassingLayer(nn.Module):
    """Single step of action-conditioned relational message passing."""

    def __init__(self, node_dim: int, edge_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.edge_mlp = _build_mlp(
            2 * node_dim + edge_dim, edge_dim, edge_dim, dropout=dropout
        )
        self.node_mlp = _build_mlp(
            node_dim + edge_dim + node_dim, node_dim, node_dim, dropout=dropout
        )
        self.norm = nn.LayerNorm(node_dim)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        a_cond: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: Node embeddings (B, N, H)
            e: Edge embeddings (B, N, N, E)
            a_cond: Per-node action conditioning (B, N, H)
            pair_mask: Valid non-self pair mask (B, N, N, 1)
        """
        b, n, _ = h.shape
        h_i = h.unsqueeze(2).expand(b, n, n, -1)
        h_j = h.unsqueeze(1).expand(b, n, n, -1)

        msg_in = torch.cat([h_i, h_j, e], dim=-1)
        m_ij = self.edge_mlp(msg_in) * pair_mask

        # Aggregate incoming messages per node i
        agg = m_ij.sum(dim=2)
        node_in = torch.cat([h, agg, a_cond], dim=-1)
        h_next = self.norm(h + self.node_mlp(node_in))
        e_next = e + m_ij
        return h_next, e_next


class VisualDynamicsNet(nn.Module):
    """Action-conditioned graph neural network for tabletop next-state prediction."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        h_dim = self.config.node_hidden_dim
        e_dim = self.config.edge_hidden_dim
        dropout = self.config.dropout

        self.node_encoder = _build_mlp(NODE_FEAT_DIM, h_dim, h_dim, dropout=dropout)
        self.edge_encoder = _build_mlp(EDGE_FEAT_DIM, e_dim, e_dim, dropout=dropout)
        self.action_encoder = _build_mlp(ACTION_COND_DIM, h_dim, h_dim, dropout=dropout)

        self.mp_layers = nn.ModuleList(
            [
                RelationalMessagePassingLayer(h_dim, e_dim, dropout=dropout)
                for _ in range(self.config.num_message_passing_steps)
            ]
        )

        # Predicts [delta_pos(2), delta_vel(2), is_stacked_logit(1)]
        self.state_head = _build_mlp(h_dim, h_dim, 5, dropout=0.0)
        # Predicts [next_contact_logit, next_stack_logit] per ordered pair (i, j)
        self.relation_head = _build_mlp(2 * h_dim + e_dim, e_dim, 2, dropout=0.0)

    @staticmethod
    def _compute_action_conditioning(
        node_features: torch.Tensor, action_vec: torch.Tensor
    ) -> torch.Tensor:
        """Condition the global action on each object's spatial offset to origin & destination."""
        b, n, _ = node_features.shape
        pos = node_features[:, :, 0:2]  # (B, N, 2)
        origin = action_vec[:, 5:7].unsqueeze(1).expand(b, n, 2)
        vec = action_vec[:, 7:9].unsqueeze(1).expand(b, n, 2)
        dest = origin + vec

        rel_origin = pos - origin
        dist_origin = torch.norm(rel_origin, dim=-1, keepdim=True)
        rel_dest = pos - dest
        dist_dest = torch.norm(rel_dest, dim=-1, keepdim=True)

        a_expand = action_vec.unsqueeze(1).expand(b, n, ACTION_DIM)
        return torch.cat(
            [a_expand, rel_origin, dist_origin, rel_dest, dist_dest], dim=-1
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        action_vec: torch.Tensor,
        node_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Predict post-interaction object states and spatial relation transitions.

        Args:
            node_features: (B, N, NODE_FEAT_DIM)
            edge_features: (B, N, N, EDGE_FEAT_DIM)
            action_vec: (B, ACTION_DIM)
            node_mask: (B, N) binary mask of valid objects
        """
        b, n, _ = node_features.shape
        if node_mask is None:
            node_mask = torch.ones((b, n), device=node_features.device, dtype=torch.float32)

        # Pair mask excludes padded nodes and self-loops
        eye = torch.eye(n, device=node_features.device, dtype=torch.float32).unsqueeze(0)
        pair_mask = (node_mask.unsqueeze(2) * node_mask.unsqueeze(1)) * (1.0 - eye)
        pair_mask_4d = pair_mask.unsqueeze(-1)

        h = self.node_encoder(node_features) * node_mask.unsqueeze(-1)
        e = self.edge_encoder(edge_features) * pair_mask_4d
        a_cond_raw = self._compute_action_conditioning(node_features, action_vec)
        a_cond = self.action_encoder(a_cond_raw) * node_mask.unsqueeze(-1)

        for layer in self.mp_layers:
            h, e = layer(h, e, a_cond, pair_mask_4d)
            h = h * node_mask.unsqueeze(-1)

        state_pred = self.state_head(h)
        delta_pos = state_pred[:, :, 0:2]
        delta_vel = state_pred[:, :, 2:4]
        stack_node_logits = state_pred[:, :, 4]

        curr_pos = node_features[:, :, 0:2]
        curr_vel = node_features[:, :, 2:4]
        pred_pos = curr_pos + delta_pos
        pred_vel = curr_vel + delta_vel

        h_i = h.unsqueeze(2).expand(b, n, n, -1)
        h_j = h.unsqueeze(1).expand(b, n, n, -1)
        rel_logits = self.relation_head(torch.cat([h_i, h_j, e], dim=-1)) * pair_mask_4d

        return {
            "delta_pos": delta_pos,
            "delta_vel": delta_vel,
            "pred_pos": pred_pos,
            "pred_vel": pred_vel,
            "stack_node_logits": stack_node_logits,
            "next_contact_logits": rel_logits[:, :, :, 0],
            "next_stack_logits": rel_logits[:, :, :, 1],
        }


def compute_dynamics_loss(
    outputs: dict[str, torch.Tensor],
    target_node_features: torch.Tensor,
    target_adjacency: torch.Tensor,
    target_stack_matrix: torch.Tensor,
    node_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked multi-task loss for positions, velocities, and relation transitions."""
    mask_sum = node_mask.sum().clamp(min=1.0)
    mask_2d = node_mask.unsqueeze(-1)

    target_pos = target_node_features[:, :, 0:2]
    target_vel = target_node_features[:, :, 2:4]
    target_stack_node = target_node_features[:, :, 5]

    pos_loss = (
        F.smooth_l1_loss(outputs["pred_pos"], target_pos, reduction="none", beta=0.05)
        * mask_2d
    ).sum() / (mask_sum * 2.0)

    vel_loss = (
        F.smooth_l1_loss(outputs["pred_vel"], target_vel, reduction="none", beta=0.05)
        * mask_2d
    ).sum() / (mask_sum * 2.0)

    stack_node_loss = (
        F.binary_cross_entropy_with_logits(
            outputs["stack_node_logits"], target_stack_node, reduction="none"
        )
        * node_mask
    ).sum() / mask_sum

    b, n = node_mask.shape
    eye = torch.eye(n, device=node_mask.device, dtype=torch.float32).unsqueeze(0)
    pair_mask = (node_mask.unsqueeze(2) * node_mask.unsqueeze(1)) * (1.0 - eye)
    pair_sum = pair_mask.sum().clamp(min=1.0)

    contact_loss = (
        F.binary_cross_entropy_with_logits(
            outputs["next_contact_logits"], target_adjacency, reduction="none"
        )
        * pair_mask
    ).sum() / pair_sum

    stack_edge_loss = (
        F.binary_cross_entropy_with_logits(
            outputs["next_stack_logits"], target_stack_matrix, reduction="none"
        )
        * pair_mask
    ).sum() / pair_sum

    total_loss = (
        10.0 * pos_loss
        + 2.0 * vel_loss
        + 0.25 * stack_node_loss
        + 0.25 * contact_loss
        + 0.25 * stack_edge_loss
    )

    with torch.no_grad():
        pos_mae = (
            torch.abs(outputs["pred_pos"] - target_pos) * mask_2d
        ).sum() / (mask_sum * 2.0)

    metrics: dict[str, float] = {
        "loss": float(total_loss.item()),
        "pos_loss": float(pos_loss.item()),
        "vel_loss": float(vel_loss.item()),
        "rel_loss": float((contact_loss + stack_edge_loss).item()),
        "pos_mae": float(pos_mae.item()),
    }
    return total_loss, metrics


def save_checkpoint(
    model: VisualDynamicsNet,
    path: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save model weights and configuration to disk."""
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.__dict__,
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_checkpoint(path: str, device: str | torch.device = "cpu") -> VisualDynamicsNet:
    """Load a VisualDynamicsNet from a saved checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**payload.get("model_config", {}))
    model = VisualDynamicsNet(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model
