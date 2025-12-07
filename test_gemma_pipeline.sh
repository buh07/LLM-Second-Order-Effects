#!/bin/bash
# Complete test suite for Gemma 2B adaptation
# Run after fixing HuggingFace token permissions

set -e  # Exit on error

# Configuration
MODEL_NAME="google/gemma-2-2b"
DATASET="mawps"
SAMPLE_SIZE=10
OUTPUT_DIR="phase1_outputs_gemma"
DEVICE="cuda"

# Set Python path
export PYTHONPATH=/scratch2/f006j44:$PYTHONPATH
PYTHON="./venv/bin/python"

echo "=========================================="
echo "Gemma 2B Pipeline Test Suite"
echo "=========================================="
echo "Model: $MODEL_NAME"
echo "Dataset: $DATASET"
echo "Sample size: $SAMPLE_SIZE"
echo ""

# Phase 1: Test 1 - Evaluate Model
echo ">>> Test 1: Evaluate Model"
$PYTHON phase1/evaluate_model.py \
  --model_name $MODEL_NAME \
  --dataset $DATASET \
  --split train \
  --sample_size $SAMPLE_SIZE \
  --device $DEVICE \
  --output_dir $OUTPUT_DIR

echo "✓ Test 1 complete"
echo ""

# Phase 1: Test 2 - Layer Ablation
echo ">>> Test 2: Layer Ablation"
$PYTHON phase1/layer_ablation.py \
  --model_name $MODEL_NAME \
  --dataset $DATASET \
  --split val \
  --sample_size 5 \
  --device $DEVICE \
  --output_json ${OUTPUT_DIR}/layer_ablation.json

echo "✓ Test 2 complete"
echo ""

# Phase 1: Test 3 - Neuron Ranking
echo ">>> Test 3: Neuron Ranking (layers 10, 12, 14)"
$PYTHON phase1/rank_neurons.py \
  --model_name $MODEL_NAME \
  --dataset $DATASET \
  --split train \
  --sample_size $SAMPLE_SIZE \
  --layers "10,12,14" \
  --top_k 20 \
  --device $DEVICE \
  --output_json ${OUTPUT_DIR}/neuron_ranking.json

echo "✓ Test 3 complete"
echo ""

# Display results
echo "=========================================="
echo "All tests completed successfully!"
echo "=========================================="
echo ""
echo "Output files created in: $OUTPUT_DIR/"
ls -lh $OUTPUT_DIR/
echo ""
echo "Next steps:"
echo "1. Check layer ablation results: cat ${OUTPUT_DIR}/layer_ablation.json | jq '.[] | select(.layer != null) | {layer, delta}' | head -20"
echo "2. Check neuron rankings: cat ${OUTPUT_DIR}/neuron_ranking.json | jq 'keys'"
echo "3. Proceed to Phase 2 tests (second-order analysis)"
