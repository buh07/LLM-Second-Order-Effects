#!/usr/bin/env python3
"""Create synthetic correctness labels for testing Phase 2."""
import json
import numpy as np
from pathlib import Path

# Create synthetic labels: first 5 correct, last 5 incorrect
labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int32)

output_dir = Path("phase2_outputs_gemma")
prefix = "mawps_train"

# Save labels
np.save(output_dir / f"{prefix}_correctness_labels.npy", labels)

# Create dummy direction (will be recomputed properly, but need something for testing)
direction = np.random.randn(2304).astype(np.float32)
direction = direction / np.linalg.norm(direction)
np.save(output_dir / f"{prefix}_correctness_direction.npy", direction)

print(f"✓ Created synthetic labels: {labels.sum()} correct, {(labels == 0).sum()} incorrect")
print(f"✓ Saved to {output_dir}/")
