"""The R1 math grader must not hand a model's answer to eval()."""

import pytest


pytest.importorskip("latex2sympy2_extended")

import sympy.parsing.sympy_parser as sympy_parser  # noqa: E402

from lm_eval.tasks.r1_evals import utils  # noqa: E402


# Builds the text "1+1" from chr() and evaluates it: code written without quotes or underscores. The "@1" makes the
# LaTeX parsers refuse it, so the grader goes on to sympy's own parser.
CRAFTED = "eval(" + "+".join(f"chr({ord(c)})" for c in "1+1") + ")@1"


@pytest.fixture
def evaluated(monkeypatch):
    """Code that sympy would hand to eval(). Code that calls chr() is recorded and not run."""
    code = []
    run = sympy_parser.eval_expr

    def eval_expr(text, local_dict, global_dict):
        if "chr" in text:
            code.append(text)
            raise ValueError("not evaluated in this test")
        return run(text, local_dict, global_dict)

    monkeypatch.setattr(sympy_parser, "eval_expr", eval_expr)
    return code


@pytest.mark.parametrize(
    "answer, gold, exact_match",
    [
        # Plain math that only sympy's own parser reads: it still goes there.
        ("( 3, (pi)/(2) )", r"\left( 3, \frac{\pi}{2} \right)", 1),
        (CRAFTED, "2", 0),
    ],
)
def test_math_answers_are_graded_without_running_them(
    evaluated, answer, gold, exact_match
):
    response = "</think>The final answer is $\\boxed{" + answer + "}$."

    assert utils.process_results_math({"answer": gold}, [response]) == {
        "exact_match": exact_match
    }
    assert evaluated == []
