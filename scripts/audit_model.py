import json
import os
import sys
import tempfile
import time
from pathlib import Path

import psutil

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.engine import LocalLLMEngine

MLFLOW_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "arabic-area-studies-audit"
DEFAULT_BENCHMARK_PATH = "data/benchmarks/arabic_core.json"


def run_audit(
    model_path: str,
    benchmark_path: str = DEFAULT_BENCHMARK_PATH,
    seed: int = 42,
) -> None:
    bench_file = Path(benchmark_path)
    if not bench_file.exists():
        raise FileNotFoundError(f"Файл бенчмарка не найден: {bench_file}")

    cases: list[dict[str, str]] = json.loads(bench_file.read_text(encoding="utf-8"))
    process = psutil.Process(os.getpid())
    ram_before_mb = round(process.memory_info().rss / (1024 * 1024), 2)
    file_size_mb = round(Path(model_path).stat().st_size / (1024 * 1024), 2)

    print(f"[1/4] Загружаем модель {Path(model_path).name} ({file_size_mb} MB)...")
    t0 = time.perf_counter()
    engine = LocalLLMEngine(model_path=model_path, n_ctx=1024, n_threads=2, seed=seed)
    load_time_sec = round(time.perf_counter() - t0, 2)
    ram_after_mb = round(process.memory_info().rss / (1024 * 1024), 2)
    ram_delta_mb = round(ram_after_mb - ram_before_mb, 2)

    meta = engine.llm.metadata or {}
    arch = str(meta.get("general.architecture", "unknown"))
    internal_name = str(meta.get("general.name", engine.model_name))
    print(
        f"[2/4] Загружено за {load_time_sec}с | Архитектура: {arch} | +RAM: {ram_delta_mb} MB"
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    report_lines = [
        f"# Протокол аудита модели: {internal_name}",
        f"- **Файл:** `{engine.model_name}` ({file_size_mb} MB)",
        f"- **Архитектура:** `{arch}`",
        f"- **Потребление RAM на CPU:** +{ram_delta_mb} MB (загрузка {load_time_sec} сек)",
        f"- **Seed:** `{seed}` | **Датасет:** `{bench_file}` ({len(cases)} кейсов)",
        "",
        "## Сравнение ответов модели с эталоном (Reference)",
    ]

    total_tokens = 0
    total_gen_time = 0.0

    with mlflow.start_run(run_name=engine.model_name) as run:
        mlflow.set_tags(
            {
                "model.file": engine.model_name,
                "model.architecture": arch,
                "model.internal_name": internal_name,
                "hardware.node": "vps-2vcpu-cpu-only",
                "benchmark.dataset": bench_file.name,
            }
        )
        mlflow.log_params(
            {"seed": seed, "n_ctx": 1024, "n_threads": 2, "temperature": 0.2}
        )
        mlflow.log_metrics(
            {
                "file_size_mb": file_size_mb,
                "load_time_sec": load_time_sec,
                "ram_delta_mb": ram_delta_mb,
            }
        )

        print(f"[3/4] Прогоняем {len(cases)} кейсов из {bench_file.name}...")
        for case in cases:
            res = engine.generate(
                prompt=case["prompt"],
                system_prompt="أنت مساعد أكاديمي خبير في الدراسات العربية والشرق أوسطية. أجب بدقة ووضوح.",
                max_tokens=160,
                temperature=0.2,
            )
            total_tokens += res.completion_tokens
            total_gen_time += res.latency_sec

            print(
                f"  -> [{case['id']}] {case['title']}: "
                f"{res.completion_tokens} tok за {res.latency_sec}с ({res.tokens_per_sec} tok/s)"
            )
            report_lines.extend(
                [
                    f"### [{case['id']}] {case['title']}",
                    f"**Запрос:** {case['prompt']}",
                    f"**Эталон (Reference):** {case['reference']}",
                    f"**Критерий проверки (Rubric):** *{case['rubric']}*",
                    f"**Ответ модели ({res.tokens_per_sec} tok/s):**\n> {res.answer}",
                    "",
                ]
            )

        avg_tps = round(total_tokens / total_gen_time, 2) if total_gen_time > 0 else 0.0
        mlflow.log_metric("avg_tokens_per_sec", avg_tps)

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_file = Path(tmp_dir) / "audit_protocol.md"
            report_file.write_text("\n".join(report_lines), encoding="utf-8")
            mlflow.log_artifact(str(report_file))

        print(
            f"[4/4] Готово! Средняя скорость: {avg_tps} tok/s | MLflow Run ID: {run.info.run_id}"
        )


if __name__ == "__main__":
    run_audit("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
