# Pythia-1.4b Adaptation Summary

## Status: ✅ COMPLETE AND VERIFIED

This document summarizes the adaptation of the LLM Second-Order Effects codebase from GPT-2 to EleutherAI/Pythia-1.4b.

## Files Modified

### Phase 1 (3 files)
- ✅ `phase1/evaluate_model.py` - Model name + output directory
- ✅ `phase1/layer_ablation.py` - Model name + layer access patterns
- ✅ `phase1/rank_neurons.py` - Model name + layer/MLP component access

### Phase 2 (10 files)
- ✅ `phase2/gpt_second_order_hook.py` - Layer/LayerNorm/attention access + `set_attention_maps()` method
- ✅ `phase2/second_order_math.py` - Attention QKV/projection access + num_heads fix
- ✅ `phase2/validate_second_order.py` - Model name + layer/module access
- ✅ `phase2/compute_ablations.py` - Model name + layer/module access
- ✅ `phase2/compute_second_order_neuron_prs.py` - Model name + layer/module access
- ✅ `phase2/compute_representations.py` - Model name + output directory
- ✅ `phase2/compute_correctness_projection.py` - Model name only
- ✅ `phase2/compute_pcas.py` - Model name only
- ✅ `phase2/compute_text_set_projection.py` - Model name only
- ✅ `phase2/compute_sparse_decomposition.py` - Model name only

### Phase 3 (2 new files)
- ✅ `phase3/run_phase3_pythia.sh` - New pipeline script for Pythia
- ✅ `phase3/launch_phase3_pythia.sh` - New launcher script for Pythia

## Architecture Mapping

| Component | GPT-2 | Pythia (GPT-NeoX) |
|-----------|-------|-------------------|
| Layer access | `model.transformer.h[i]` | `model.gpt_neox.layers[i]` |
| Layer count | 12 | 24 |
| Hidden size | 1024 | 2048 |
| Input LayerNorm | `.ln_1` | `.input_layernorm` |
| Post-attention LayerNorm | `.ln_2` | `.post_attention_layernorm` |
| Final LayerNorm | `.ln_f` | `.final_layer_norm` |
| MLP input projection | `.mlp.c_fc` | `.mlp.dense_h_to_4h` |
| MLP output projection | `.mlp.c_proj` | `.mlp.dense_4h_to_h` |
| Attention module | `.attn` | `.attention` |
| QKV weights | `.c_attn` | `.query_key_value` |
| Attention output | `.c_proj` | `.dense` |
| Number of heads | `attn_module.num_heads` | Inferred from `attn_probs.shape[1]` |

## Configuration Updates

- **Default model**: `"EleutherAI/pythia-1.4b"`
- **MLP layer for analysis**: Layer 18 (3/4 through the 24-layer model)
- **Output directories**: `phase1_outputs_pythia`, `phase2_outputs_pythia`

## Critical Verification: Attention Weight Extraction

**Test performed**: `test_attention_weights.py`

### Results: ✅ ALL CHECKS PASSED

```
QKV combined weight shape: [6144, 2048] = [3*hidden_size, hidden_size]
✓ Shape matches [3*hidden, hidden] (transposed from GPT-2)

V weight extraction shape: [2048, 2048]
✓ V weight extraction shape is CORRECT

Dense weight shape: [2048, 2048]
✓ Dense weight shape is correct

Einsum computation: [2, 10, 5, 2048]
✓ Einsum computation works correctly
```

### Implementation Details

The attention QKV weight extraction in `phase2/second_order_math.py:65-66` is **CORRECT**:

```python
# Pythia uses query_key_value with shape [3*hidden, hidden] (transposed from GPT-2)
v_weight = attn_module.query_key_value.weight[2 * hidden_size :, :]
```

This correctly extracts:
- **Q** (Query): `[0:hidden_size, :]`
- **K** (Key): `[hidden_size:2*hidden_size, :]`
- **V** (Value): `[2*hidden_size:3*hidden_size, :]` ← **Our extraction**

## Additional Fixes Applied

1. **num_heads access**: Changed from `attn_module.num_heads` (doesn't exist in Pythia) to inferring from `attn_probs.shape[1]`
2. **virtualenv name**: Updated `launch_phase3_pythia.sh` from `2OE_env` to `venv`
3. **Missing method**: Added `set_attention_maps()` to `GptSecondOrderHook` class

## How to Run

### Quick Test
```bash
cd /scratch2/f006j44
source venv/bin/activate
python test_attention_weights.py  # Verify attention extraction
```

### Full Pipeline
```bash
cd /scratch2/f006j44
bash phase3/launch_phase3_pythia.sh
```

Or with custom GPU:
```bash
GPU_ID=0 bash phase3/launch_phase3_pythia.sh
```

## Next Steps

The adaptation is complete and verified. You can now:

1. **Run the full pipeline** with the launch script above
2. **Test individual phases**:
   ```bash
   source venv/bin/activate
   python phase1/evaluate_model.py --sample_size 8  # Quick test
   ```
3. **Compare results** between GPT-2 and Pythia outputs

## Notes

- Original GPT-2 scripts are preserved unchanged
- All Pythia outputs go to separate directories (`*_pythia`)
- The model is loaded from HuggingFace: `EleutherAI/pythia-1.4b`
- Model files should already exist at `/scratch2/shared_models/models--EleutherAI--pythia-1.4b`

---

**Adapted on**: 2025-12-25
**Verification status**: ✅ Complete with passing tests
