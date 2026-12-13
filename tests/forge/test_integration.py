"""One real-model smoke run. Marked ``integration`` (deselected by default) and skipped
unless ``JAZ_FORGE_MODEL`` names a model whose API key is set."""

from __future__ import annotations

import os

import pytest

from jaz.forge import Constraints, generate
from jaz.llm import LiteLLM


@pytest.mark.integration
def test_real_model_generates_a_passing_script():
    model = os.environ.get("JAZ_FORGE_MODEL")
    if not model:
        pytest.skip("set JAZ_FORGE_MODEL (and its provider's API key) to run")
    result = generate(
        "A function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumerics, "
        "and a main that prints is_palindrome('A man, a plan, a canal: Panama').",
        constraints=Constraints(allowed_dependencies=[]),
        llm=LiteLLM(model=model),
        max_iterations=4,
        cost_budget=0.50,
    )
    assert result.passed, result.summary()
