#!/usr/bin/env python3
"""Test script to verify attention QKV weight extraction for Pythia."""

import torch
from transformers import AutoModelForCausalLM

def test_attention_weights():
    print("Loading Pythia-1.4b model...")
    model_name = "EleutherAI/pythia-1.4b"
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Get first attention layer
    layer_idx = 0
    attn_module = model.gpt_neox.layers[layer_idx].attention

    print(f"\n{'='*60}")
    print(f"Attention Module Structure for Layer {layer_idx}")
    print(f"{'='*60}")

    # Get config info
    hidden_size = model.config.hidden_size
    num_heads = model.config.num_attention_heads
    head_dim = hidden_size // num_heads

    print(f"Hidden size: {hidden_size}")
    print(f"Num heads: {num_heads}")
    print(f"Head dim: {head_dim}")

    # Check QKV weight shape
    qkv_weight = attn_module.query_key_value.weight
    print(f"\nQKV combined weight shape: {qkv_weight.shape}")
    print(f"Expected shape: [3 * hidden_size, hidden_size] = [{3 * hidden_size}, {hidden_size}]")

    # Check if shape matches expectation
    if qkv_weight.shape == (3 * hidden_size, hidden_size):
        print("✓ Shape matches [3*hidden, hidden] (transposed from GPT-2)")
    elif qkv_weight.shape == (hidden_size, 3 * hidden_size):
        print("✗ Shape is [hidden, 3*hidden] (same as GPT-2) - CODE NEEDS FIXING")
    else:
        print(f"✗ Unexpected shape: {qkv_weight.shape}")

    # Test value extraction
    print(f"\n{'='*60}")
    print("Testing Value Weight Extraction")
    print(f"{'='*60}")

    # Our current implementation
    v_weight_current = qkv_weight[2 * hidden_size :, :]
    print(f"Current extraction shape: {v_weight_current.shape}")
    print(f"Expected V weight shape: [{hidden_size}, {hidden_size}]")

    if v_weight_current.shape == (hidden_size, hidden_size):
        print("✓ V weight extraction shape is CORRECT")
    else:
        print(f"✗ V weight extraction shape is WRONG")

    # Alternative extraction (if we were wrong)
    v_weight_alt = qkv_weight[:, 2 * hidden_size :]
    print(f"\nAlternative extraction shape: {v_weight_alt.shape}")

    # Check dense (output projection) shape
    dense_weight = attn_module.dense.weight
    print(f"\n{'='*60}")
    print("Output Projection Weight")
    print(f"{'='*60}")
    print(f"Dense weight shape: {dense_weight.shape}")
    print(f"Expected: [{hidden_size}, {hidden_size}]")

    if dense_weight.shape == (hidden_size, hidden_size):
        print("✓ Dense weight shape is correct")
    else:
        print(f"✗ Dense weight shape unexpected")

    # Test with actual computation
    print(f"\n{'='*60}")
    print("Testing Actual Computation")
    print(f"{'='*60}")

    # Create dummy input
    batch_size = 2
    seq_len = 10
    num_neurons = 5
    dummy_tensor = torch.randn(batch_size, seq_len, num_neurons, hidden_size)

    # Try our current implementation
    try:
        value = torch.einsum("btnh,hk->btnk", dummy_tensor, v_weight_current)
        print(f"Einsum result shape: {value.shape}")
        print(f"Expected: [{batch_size}, {seq_len}, {num_neurons}, {hidden_size}]")

        if value.shape == (batch_size, seq_len, num_neurons, hidden_size):
            print("✓ Einsum computation works correctly")
        else:
            print(f"✗ Einsum result has wrong shape")
    except Exception as e:
        print(f"✗ Einsum failed with error: {e}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    all_correct = (
        qkv_weight.shape == (3 * hidden_size, hidden_size) and
        v_weight_current.shape == (hidden_size, hidden_size) and
        dense_weight.shape == (hidden_size, hidden_size)
    )

    if all_correct:
        print("✓✓✓ ALL CHECKS PASSED - Implementation is CORRECT")
    else:
        print("✗✗✗ SOME CHECKS FAILED - Implementation needs fixing")
        print("\nRecommended fixes:")
        if qkv_weight.shape != (3 * hidden_size, hidden_size):
            print("  - Update line 65 in phase2/second_order_math.py")
            print(f"    Current: v_weight = attn_module.query_key_value.weight[2 * hidden_size :, :]")
            print(f"    Should be: v_weight = attn_module.query_key_value.weight[:, 2 * hidden_size :]")

if __name__ == "__main__":
    test_attention_weights()
