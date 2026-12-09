"""Tests for the PyTorch VisualDynamicsNet forward/backward pass and checkpointing."""

from __future__ import annotations

import torch

from visual_dynamics.config import EnvConfig, ModelConfig
from visual_dynamics.env import TabletopEnv
from visual_dynamics.model import (
    VisualDynamicsNet,
    compute_dynamics_loss,
    load_checkpoint,
    save_checkpoint,
)
from visual_dynamics.perception import SceneGraphEncoder


def test_model_forward_and_backward_pass():
    env = TabletopEnv(EnvConfig(max_objects=4, seed=9))
    encoder = SceneGraphEncoder()
    transitions = env.generate_dataset(num_episodes=2, steps_per_episode=2)

    batch_t = encoder.encode_batch([tr.state_t for tr in transitions], max_objects=4)
    batch_t1 = encoder.encode_batch([tr.state_t1 for tr in transitions], max_objects=4)
    actions = torch.stack([torch.from_numpy(tr.action.to_array()) for tr in transitions])

    model = VisualDynamicsNet(
        ModelConfig(node_hidden_dim=64, edge_hidden_dim=64, num_message_passing_steps=2)
    )
    out = model(
        batch_t["node_features"],
        batch_t["edge_features"],
        actions,
        batch_t["node_mask"],
    )

    assert out["pred_pos"].shape == (4, 4, 2)
    assert out["pred_vel"].shape == (4, 4, 2)
    assert out["next_contact_logits"].shape == (4, 4, 4)
    assert out["next_stack_logits"].shape == (4, 4, 4)

    loss, metrics = compute_dynamics_loss(
        out,
        batch_t1["node_features"],
        batch_t1["adjacency"],
        batch_t1["stack_matrix"],
        batch_t["node_mask"],
    )
    assert torch.isfinite(loss)
    assert metrics["loss"] > 0.0

    loss.backward()
    grad_norms = [
        p.grad.norm().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert any(g > 0.0 for g in grad_norms)


def test_checkpoint_save_and_load(tmp_path):
    ckpt_path = tmp_path / "model.pt"
    model = VisualDynamicsNet(ModelConfig(node_hidden_dim=32, edge_hidden_dim=32))
    save_checkpoint(model, str(ckpt_path), extra={"epoch": 1})

    loaded = load_checkpoint(str(ckpt_path))
    for p1, p2 in zip(model.parameters(), loaded.parameters()):
        assert torch.allclose(p1, p2)
