"""Adapters that normalize transformer architectures for second-order scripts."""

from __future__ import annotations

from typing import List

import torch


class BaseAdapter:
    """Normalize access to transformer blocks and projections."""

    def __init__(self, model) -> None:
        self.model = model
        self.hidden_size = getattr(model.config, "hidden_size", getattr(model.config, "n_embd"))

    def blocks(self) -> List[torch.nn.Module]:
        raise NotImplementedError

    def final_layer_norm(self) -> torch.nn.Module:
        raise NotImplementedError

    def pre_layer_norm(self, block) -> torch.nn.Module:
        raise NotImplementedError

    def attention_module(self, block) -> torch.nn.Module:
        raise NotImplementedError

    def mlp_activation_module(self, block) -> torch.nn.Module:
        raise NotImplementedError

    def mlp_width(self, block) -> int:
        raise NotImplementedError

    def mlp_proj_weight(self, block, neuron_indices: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def attention_value_weight(self, attn_module) -> torch.Tensor:
        raise NotImplementedError

    def attention_output_weight(self, attn_module) -> torch.Tensor:
        raise NotImplementedError

    def attention_num_heads(self, attn_module) -> int:
        raise NotImplementedError


class Gpt2Adapter(BaseAdapter):
    def blocks(self):
        return self.model.transformer.h

    def final_layer_norm(self):
        return self.model.transformer.ln_f

    def pre_layer_norm(self, block):
        return block.ln_1

    def attention_module(self, block):
        return block.attn

    def mlp_activation_module(self, block):
        return block.mlp.act

    def mlp_width(self, block):
        return block.mlp.c_proj.weight.shape[0]

    def mlp_proj_weight(self, block, neuron_indices: torch.Tensor) -> torch.Tensor:
        weight = block.mlp.c_proj.weight
        return weight.index_select(0, neuron_indices)

    def attention_value_weight(self, attn_module) -> torch.Tensor:
        hidden = attn_module.c_proj.weight.shape[0]
        return attn_module.c_attn.weight[:, 2 * hidden :]

    def attention_output_weight(self, attn_module) -> torch.Tensor:
        return attn_module.c_proj.weight

    def attention_num_heads(self, attn_module) -> int:
        return getattr(attn_module, "num_heads")


class PhiAdapter(BaseAdapter):
    def blocks(self):
        return self.model.model.layers

    def final_layer_norm(self):
        return self.model.model.final_layernorm

    def pre_layer_norm(self, block):
        return block.input_layernorm

    def attention_module(self, block):
        return block.self_attn

    def mlp_activation_module(self, block):
        return block.mlp.activation_fn

    def mlp_width(self, block):
        return block.mlp.fc1.out_features

    def mlp_proj_weight(self, block, neuron_indices: torch.Tensor) -> torch.Tensor:
        weight = block.mlp.fc2.weight.transpose(0, 1)
        return weight.index_select(0, neuron_indices)

    def attention_value_weight(self, attn_module) -> torch.Tensor:
        return attn_module.v_proj.weight

    def attention_output_weight(self, attn_module) -> torch.Tensor:
        return attn_module.dense.weight

    def attention_num_heads(self, attn_module) -> int:
        if hasattr(attn_module, "num_heads"):
            return attn_module.num_heads
        if hasattr(attn_module, "num_attention_heads"):
            return attn_module.num_attention_heads
        raise AttributeError("Phi attention module missing num_heads attribute")


def get_transformer_adapter(model) -> BaseAdapter:
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return Gpt2Adapter(model)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return PhiAdapter(model)
    raise ValueError("Unsupported transformer architecture for second-order analysis")
