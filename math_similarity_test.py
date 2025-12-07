"""
Quick test: Math problem similarity using sentence transformers
This mimics CLIP's similarity task but for math problems

Run: python math_similarity_test.py
"""

from sentence_transformers import SentenceTransformer
import numpy as np
import torch

# Load a pre-trained embedding model (similar to CLIP's text encoder)
model = SentenceTransformer('all-MiniLM-L6-v2')  # Small and fast
# For better math: try 'sentence-transformers/all-mpnet-base-v2'

# Define math categories (like ImageNet classes in CLIP)
math_categories = [
    "algebra problem",
    "geometry problem",
    "calculus problem",
    "trigonometry problem",
    "probability problem",
    "linear algebra problem"
]

# Test math problems (like images in CLIP)
math_problems = [
    "Solve for x: 2x + 5 = 13",
    "Find the area of a circle with radius 5",
    "What is the derivative of x squared?",
    "Calculate sin(45 degrees)",
    "What is the probability of rolling a 6 on a die?",
    "Find the determinant of a 2x2 matrix"
]

# Encode categories (like CLIP's text encoder)
category_embeddings = model.encode(math_categories, convert_to_tensor=True)
category_embeddings = torch.nn.functional.normalize(category_embeddings, dim=-1)

# Encode problems (like CLIP's image encoder)
problem_embeddings = model.encode(math_problems, convert_to_tensor=True)
problem_embeddings = torch.nn.functional.normalize(problem_embeddings, dim=-1)

# Compute similarity (exactly like CLIP!)
similarity_matrix = problem_embeddings @ category_embeddings.T

print("Math Problem → Category Similarities:")
print("=" * 80)

for i, problem in enumerate(math_problems):
    print(f"\nProblem: {problem}")
    similarities = similarity_matrix[i].cpu().numpy()

    # Get top 3 matches
    top_indices = np.argsort(similarities)[::-1][:3]

    for rank, idx in enumerate(top_indices, 1):
        print(f"  {rank}. {math_categories[idx]:<25} (similarity: {similarities[idx]:.3f})")

print("\n" + "=" * 80)
print("\nThis is your baseline! Now you can:")
print("1. Hook into the model's layers to see which neurons affect these similarities")
print("2. Apply the second-order analysis from CLIP-2OE")
print("3. Interpret which neurons detect 'algebra concepts' vs 'geometry concepts'")
