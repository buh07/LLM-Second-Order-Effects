"""Prompt construction helpers shared across Phase 2 scripts."""

from __future__ import annotations

import re
from dataclasses import dataclass

from llm_datasets.math_dataset_loader import MathExample


DEFAULT_PROMPT_TEMPLATE = (
    "Solve the problem carefully. Use one or two short sentences to show the math, "
    "then finish with a line formatted exactly as 'Final Answer: <number>'.\n"
    "Problem: {problem}\n"
    "Reasoning:"
)


def build_inference_prompt(example: MathExample, template: str = DEFAULT_PROMPT_TEMPLATE) -> str:
    """Return the text shown to the language model for inference."""

    if example.dataset == "mawps_arithmetic":
        expr = example.prompt.strip()
        return (
            "Solve this expression exactly and respond with only the final number.\n"
            f"Expression: {expr}\n"
            "Answer:"
        )
    return template.format(problem=example.prompt.strip())


def build_supervised_prompt(example: MathExample) -> str:
    """Prompt that includes the reference answer for teacher-forcing tasks."""

    answer = example.answer or example.reasoning
    return f"{build_inference_prompt(example)} {answer}".strip()


def extract_numeric_answer(text: str) -> str:
    """Heuristic to recover the final numeric answer from generated text."""

    if not text:
        return ""
    final_match = re.search(r"final answer\s*:\s*([^\n\r]+)", text, flags=re.IGNORECASE)
    search_region = final_match.group(1) if final_match else text
    search_region = search_region.replace(",", " ")
    number_match = re.search(r"[-+]?\d*\.?\d+(?:/\d+)?", search_region)
    if number_match:
        return number_match.group(0).strip()
    tokens = [tok.strip().lower() for tok in search_region.split() if tok.strip()]
    return tokens[-1] if tokens else ""


@dataclass(frozen=True)
class RecordMetadata:
    """Minimal metadata that accompanies saved representations."""

    dataset: str
    split: str
    index: int
    prompt: str
    answer: str
