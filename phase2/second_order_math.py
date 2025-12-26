"""Numerical helpers for second-order neuron calculations."""

from __future__ import annotations

import torch

from phase2.gpt_second_order_hook import LayerNormStats


def apply_mlp_post(post_activation: torch.Tensor, proj_weight: torch.Tensor) -> torch.Tensor:
    """Project post-activation neuron outputs through dense_4h_to_h.

    Args:
        post_activation: Tensor with shape [B, T, neurons].
        proj_weight: Selected rows from dense_4h_to_h.weight [neurons, hidden_dim].

    Returns:
        Tensor with shape [B, T, neurons, hidden_dim].
    """

    projected = torch.einsum("btn,nm->btnm", post_activation, proj_weight)
    return projected


def apply_layer_norm_linear(
    tensor: torch.Tensor,
    stats: LayerNormStats,
    layer_norm: torch.nn.LayerNorm,
) -> torch.Tensor:
    """Apply the linearized effect of layer norm to neuron contributions."""

    mean = stats.mean.unsqueeze(2)
    std = stats.std.unsqueeze(2).clamp_min(1e-6)
    centered = tensor - mean
    normalized = centered / std
    weight = layer_norm.weight.view(1, 1, 1, -1)
    bias = layer_norm.bias.view(1, 1, 1, -1)
    return normalized * weight + bias


def attention_to_final_token(
    tensor: torch.Tensor,
    attn_probs: torch.Tensor,
    attn_module,
    target_positions: torch.Tensor,
) -> torch.Tensor:
    """Propagate neuron contributions through a single attention layer.

    Args:
        tensor: [B, T, neurons, hidden_dim], normalized residual stream.
        attn_probs: [B, heads, seq, seq] attention maps.
        attn_module: Attention module for the layer.
        target_positions: [B] indices of the final token per example.

    Returns:
        Contributions at the final token after the attention output,
        shaped [B, neurons, hidden_dim].
    """

    hidden_size = tensor.shape[-1]
    # Infer num_heads from attention probs shape [B, heads, seq, seq]
    num_heads = attn_probs.shape[1]
    head_dim = hidden_size // num_heads

    # Pythia uses query_key_value with shape [3*hidden, hidden] (transposed from GPT-2)
    v_weight = attn_module.query_key_value.weight[2 * hidden_size :, :]
    value = torch.einsum("btnh,hk->btnk", tensor, v_weight)
    value = value.view(tensor.shape[0], tensor.shape[1], tensor.shape[2], num_heads, head_dim)
    value = value.permute(0, 3, 1, 2, 4)  # [B, heads, T, neurons, head_dim]

    batch_size = tensor.shape[0]
    device = attn_probs.device
    target_positions = target_positions.to(device)
    batch_idx = torch.arange(batch_size, device=device)
    weights = attn_probs[batch_idx, :, target_positions, :]  # [B, heads, T]

    context = torch.einsum("bht,bhtnd->bhnd", weights, value)
    context = context.permute(0, 2, 1, 3).contiguous().view(batch_size, tensor.shape[2], hidden_size)

    projected = torch.einsum("bnh,hk->bnk", context, attn_module.dense.weight)
    return projected


def apply_final_layer_norm(
    tensor: torch.Tensor,
    stats: LayerNormStats,
    layer_norm: torch.nn.LayerNorm,
    target_positions: torch.Tensor,
) -> torch.Tensor:
    """Map attention contributions into the final residual stream."""

    batch_size = tensor.shape[0]
    device = tensor.device
    batch_idx = torch.arange(batch_size, device=device)
    mean = stats.mean.to(device)[batch_idx, target_positions].unsqueeze(1)
    std = stats.std.to(device)[batch_idx, target_positions].unsqueeze(1).clamp_min(1e-6)
    centered = tensor - mean
    normalized = centered / std
    weight = layer_norm.weight.view(1, 1, -1)
    bias = layer_norm.bias.view(1, 1, -1)
    return normalized * weight + bias


def project_to_direction(
    tensor: torch.Tensor,
    direction: torch.Tensor,
) -> torch.Tensor:
    """Project per-neuron contributions onto a direction vector."""

    direction = direction / direction.norm().clamp_min(1e-6)
    if tensor.ndim > 3:
        tensor = tensor.view(tensor.shape[0], tensor.shape[1], -1)
    if tensor.shape[-1] != direction.shape[-1]:
        raise ValueError(
            f"Tensor hidden dimension {tensor.shape[-1]} does not match direction {direction.shape[-1]}"
        )
    return torch.einsum("bnh,h->bn", tensor, direction)
