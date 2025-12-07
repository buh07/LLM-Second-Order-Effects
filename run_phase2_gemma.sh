#!/bin/bash
# Phase 2: Second-Order Analysis for Gemma 2B
# Prerequisites: Phase 1 outputs in phase1_outputs_gemma/

set -e  # Exit on error

# Configuration
MODEL_NAME="google/gemma-2-2b"
DATASET="mawps"
SAMPLE_SIZE=10
TARGET_LAYER=18  # Middle layer from our neuron ranking
OUTPUT_DIR="phase2_outputs_gemma"
PHASE1_DIR="phase1_outputs_gemma"
DEVICE="cuda"

export PYTHONPATH=/scratch2/f006j44:$PYTHONPATH
PYTHON="./venv/bin/python"

echo "=========================================="
echo "Phase 2: Second-Order Analysis - Gemma 2B"
echo "=========================================="
echo "Model: $MODEL_NAME"
echo "Target Layer: $TARGET_LAYER"
echo ""

# Step 1: Compute Representations
echo ">>> Step 1: Computing token-level representations"
$PYTHON phase2/compute_representations.py \
  --model_name $MODEL_NAME \
  --dataset $DATASET \
  --split train \
  --sample_size $SAMPLE_SIZE \
  --device $DEVICE \
  --output_dir $OUTPUT_DIR

echo "✓ Step 1 complete"
echo ""

# Step 2: Compute Correctness Projection
echo ">>> Step 2: Computing correctness direction"
# Note: Using label_source=phase2 to generate fresh answers since Phase 1 had all incorrect
$PYTHON phase2/compute_correctness_projection.py \
  --model_name $MODEL_NAME \
  --dataset $DATASET \
  --split train \
  --sample_size 50 \
  --label_source phase2 \
  --device $DEVICE \
  --output_dir $OUTPUT_DIR

echo "✓ Step 2 complete"
echo ""

# Step 3: Compute Second-Order Neuron PRS
echo ">>> Step 3: Computing second-order neuron projections (layer $TARGET_LAYER)"
$PYTHON phase2/compute_second_order_neuron_prs.py \
  --model_name $MODEL_NAME \
  --dataset $DATASET \
  --split train \
  --sample_size 5 \
  --batch_size 1 \
  --mlp_layer $TARGET_LAYER \
  --max_neurons 20 \
  --neuron_indices_path ${PHASE1_DIR}/neuron_ranking.json \
  --correctness_direction ${OUTPUT_DIR}/mawps_train_correctness_direction.npy \
  --device $DEVICE \
  --output_dir $OUTPUT_DIR

echo "✓ Step 3 complete"
echo ""

# Step 4: Compute PCAs
echo ">>> Step 4: Computing PCA decomposition"
$PYTHON phase2/compute_pcas.py \
  --second_order_path ${OUTPUT_DIR}/mawps_train_second_order_layer${TARGET_LAYER}.npy \
  --output_dir $OUTPUT_DIR

echo "✓ Step 4 complete"
echo ""

# Step 5: Validate Second-Order (optional check)
echo ">>> Step 5: Validating second-order reconstruction"
$PYTHON phase2/validate_second_order.py \
  --model_name $MODEL_NAME \
  --dataset $DATASET \
  --split val \
  --sample_size 3 \
  --mlp_layer $TARGET_LAYER \
  --max_neurons 20 \
  --neuron_indices_path ${PHASE1_DIR}/neuron_ranking.json \
  --device $DEVICE

echo "✓ Step 5 complete"
echo ""

# Display results
echo "=========================================="
echo "Phase 2 Complete!"
echo "=========================================="
echo ""
echo "Output files in: $OUTPUT_DIR/"
ls -lh $OUTPUT_DIR/
echo ""
echo "Next steps:"
echo "1. Check second-order tensors: ls -lh ${OUTPUT_DIR}/*second_order*.npy"
echo "2. Check PCA outputs: ls -lh ${OUTPUT_DIR}/*pca*.npy"
echo "3. Run sparse decomposition and ablations for deeper analysis"
