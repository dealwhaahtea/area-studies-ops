import json
from pathlib import Path

from scripts.audit_model import evaluate_response


def test_arabic_references_pass_scoring() -> None:
    """Minimum Functionality Test: эталонные ответы из arabic_core.json обязаны проходить проверку."""
    cases = json.loads(
        Path("data/benchmarks/arabic_core.json").read_text(encoding="utf-8")
    )
    for case in cases:
        case_id = case["id"]
        res = evaluate_response(
            answer=case["reference"],
            must_include=case["must_include"],
            must_not_include=case["must_not_include"],
            forbid_cjk=True,
        )
        assert res.passed, f"Reference failed for {case_id}: {res.reasons}"


def test_cjk_leakage_invariance() -> None:
    """Directional Expectation Test: утечка CJK-символов в арабский ответ обязана давать FAIL."""
    # \u9884\u5148 = китайские иероглифы, имитирующие code-switching модели Qwen
    leaked_answer = "test \u0631\u0628\u062d \u0631\u0623\u0633 \u0627\u0644\u0645\u0627\u0644 \u9884\u5148"
    res = evaluate_response(
        answer=leaked_answer,
        must_include=[
            "\u0631\u0628\u062d",
            "\u0631\u0623\u0633 \u0627\u0644\u0645\u0627\u0644",
        ],
        must_not_include=[],
        forbid_cjk=True,
    )
    assert not res.passed
    assert any("Code-Switching" in r for r in res.reasons)
