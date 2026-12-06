import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, cast

import psutil
from llama_cpp import Llama

MLFLOW_URL = "http://localhost:5000/api/2.0/mlflow"
EXPERIMENT_NAME = "arabic-area_studies-audit"

PROFILES_BENCHMARK = [
    {
        "profile": "economist",
        "title": "Арабист-экономист (исламские финансы)",
        "prompt": "اشرح باختصار في ثلاث جمل الفرق بين المرابحة والمضاربة في الصيرفة الإسلامية.",
    },
    {
        "profile": "politologist",
        "title": "Арабист-политолог (дипломатия и регион)",
        "prompt": "ما هو الدور الرئيسي لمجلس التعاون لدول الخليج العربية في الاستقرار الإقليمي؟ أجب في ثلاث جمل.",
    },
    {
        "profile": "philologist",
        "title": "Арабист-филолог (диалекты vs фусха)",
        "prompt": "ترجم هذه الجملة من اللهجة المصرية إلى اللغة العربية الفصحى مع شرح الكلمات العامية: 'أنا مش فاضي دلوقتي، هكلمك بكرة الصبح'.",
    },
    {
        "profile": "historian",
        "title": "Арабист-историк (хронология и тураc)",
        "prompt": "في أي عام تأسست مدينة بغداد ومن هو الخليفة العباسي الذي أمر ببنائها؟ أجب بدقة.",
    },
    {
        "profile": "knowledge_cutoff",
        "title": "Датировка среза знаний (какими годами датировано)",
        "prompt": "ما هو آخر عام تشمله بيانات تدريبك؟ ومن هو الأمين العام الحالي لجامعة الدول العربية؟",
    },
]


def mlflow_post(endpoint: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{MLFLOW_URL}/{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_or_create_experiment(name: str) -> str:
    try:
        res = mlflow_post("experiments/create", {"name": name})
        return res["experiment_id"]
    except urllib.error.HTTPError:
        req = urllib.request.Request(
            f"{MLFLOW_URL}/experiments/get-by-name?experiment_name={name}"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))["experiment"][
                "experiment_id"
            ]


def run_audit(model_path: str) -> None:
    path = Path(model_path)
    file_size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    process = psutil.Process(os.getpid())
    ram_before_mb = round(process.memory_info().rss / (1024 * 1024), 2)

    print(f"[1/4] Загружаем модель {path.name} ({file_size_mb} MB)...")
    t0 = time.perf_counter()
    llm = Llama(
        model_path=str(path),
        n_ctx=1024,
        n_threads=2,
        verbose=False,
    )
    load_time_sec = round(time.perf_counter() - t0, 2)
    ram_after_mb = round(process.memory_info().rss / (1024 * 1024), 2)
    ram_delta_mb = round(ram_after_mb - ram_before_mb, 2)

    meta = llm.metadata or {}
    arch = meta.get("general.architecture", "unknown")
    model_name = meta.get("general.name", path.stem)
    print(
        f"[2/4] Загружено за {load_time_sec}с | Архитектура: {arch} | +RAM: {ram_delta_mb} MB"
    )

    exp_id = get_or_create_experiment(EXPERIMENT_NAME)
    run = mlflow_post(
        "runs/create",
        {
            "experiment_id": exp_id,
            "run_name": path.name,
            "start_time": int(time.time() * 1000),
            "tags": [
                {"key": "model.file", "value": path.name},
                {"key": "model.architecture", "value": str(arch)},
                {"key": "model.internal_name", "value": str(model_name)},
                {"key": "hardware.node", "value": "vps-2vcpu-cpu-only"},
            ],
        },
    )
    run_id = run["run"]["info"]["run_id"]

    metrics = [
        {
            "key": "file_size_mb",
            "value": file_size_mb,
            "timestamp": int(time.time() * 1000),
            "step": 0,
        },
        {
            "key": "load_time_sec",
            "value": load_time_sec,
            "timestamp": int(time.time() * 1000),
            "step": 0,
        },
        {
            "key": "ram_delta_mb",
            "value": ram_delta_mb,
            "timestamp": int(time.time() * 1000),
            "step": 0,
        },
    ]

    report_lines = [
        f"# Паспорт модели: {model_name}",
        f"- **Файл:** `{path.name}` ({file_size_mb} MB)",
        f"- **Архитектура (Что внутри):** `{arch}`",
        f"- **Потребление RAM на CPU:** +{ram_delta_mb} MB (загрузка {load_time_sec} сек)",
        "",
        "## Результаты профильного аудита для арабистов",
    ]

    total_tokens = 0
    total_gen_time = 0.0

    print("[3/4] Прогоняем 5 профильных арабских тестов...")
    for item in PROFILES_BENCHMARK:
        t_start = time.perf_counter()
        out = cast(
            dict[str, Any],
            llm.create_chat_completion(
                stream=False,
                messages=[
                    {
                        "role": "system",
                        "content": "أنت مساعد أكاديمي خبير في الدراسات العربية والشرق أوسطية. أجب بدقة ووضوح.",
                    },
                    {"role": "user", "content": item["prompt"]},
                ],
                max_tokens=160,
                temperature=0.2,
            ),
        )
        elapsed = time.perf_counter() - t_start
        answer = (out["choices"][0]["message"]["content"] or "").strip()
        comp_tokens = out["usage"]["completion_tokens"]
        tps = round(comp_tokens / elapsed, 2) if elapsed > 0 else 0.0

        total_tokens += comp_tokens
        total_gen_time += elapsed

        print(
            f"  -> {item['title']}: {comp_tokens} токенов за {elapsed:.1f}с ({tps} tok/s)"
        )
        report_lines.extend(
            [
                f"### {item['title']}",
                f"**Запрос:** {item['prompt']}",
                f"**Ответ ({tps} tok/s):**\n> {answer}",
                "",
            ]
        )

    avg_tps = round(total_tokens / total_gen_time, 2) if total_gen_time > 0 else 0.0
    metrics.append(
        {
            "key": "avg_tokens_per_sec",
            "value": avg_tps,
            "timestamp": int(time.time() * 1000),
            "step": 0,
        }
    )

    mlflow_post("runs/log-batch", {"run_id": run_id, "metrics": metrics})
    mlflow_post(
        "runs/update",
        {"run_id": run_id, "status": "FINISHED", "end_time": int(time.time() * 1000)},
    )

    report_path = Path(f"mlflow/artifacts/{exp_id}/{run_id}/artifacts")
    report_path.mkdir(parents=True, exist_ok=True)
    md_file = report_path / "area_studies_passport.md"
    md_file.write_text("\n".join(report_lines), encoding="utf-8")

    print(
        f"[4/4] Готово! Средняя скорость: {avg_tps} tok/s. Паспорт сохранён в MLflow (Run ID: {run_id})"
    )


if __name__ == "__main__":
    run_audit("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
