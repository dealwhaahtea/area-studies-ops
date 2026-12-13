import json
from pathlib import Path

import pytest

from app.schemas import BenchmarkCase

BENCHMARK_FILES = sorted(Path("data/benchmarks").glob("*.json"))


def test_benchmark_files_exist() -> None:
    assert (
        len(BENCHMARK_FILES) >= 2
    ), "Ожидаются как минимум arabic_core.json и zh_core.json"


@pytest.mark.parametrize("bench_path", BENCHMARK_FILES, ids=lambda p: p.name)
def test_benchmark_schema_and_uniqueness(bench_path: Path) -> None:
    raw_items = json.loads(bench_path.read_text(encoding="utf-8"))
    assert isinstance(raw_items, list) and len(raw_items) > 0

    seen_ids: set[str] = set()
    for item in raw_items:
        case = BenchmarkCase.model_validate(item)
        assert case.id not in seen_ids, f"Дубликат id={case.id} в {bench_path.name}"
        seen_ids.add(case.id)
