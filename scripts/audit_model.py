import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import mlflow
import psutil
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.engine import LocalLLMEngine
from app.schemas import BenchmarkCase

app = typer.Typer(help="Unified Area Studies LLM Evaluation CLI (Arabic & Chinese)")

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]+")
ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
ALEF_VARIANTS = re.compile(r"[\u0622\u0623\u0625]")

SYSTEM_PROMPTS = {
    "ar": "\u0623\u0646\u062a \u0645\u0633\u0627\u0639\u062f \u0623\u0643\u0627\u062f\u064a\u0645\u064a \u062e\u0628\u064a\u0631 \u0641\u064a \u0627\u0644\u062f\u0631\u0627\u0633\u0627\u062a \u0627\u0644\u0639\u0631\u0628\u064a\u0629. \u0623\u062c\u0628 \u0628\u062f\u0642\u0629 \u0648\u0648\u0636\u0648\u062d.",
    "zh": "\u4f60\u662f\u4e00\u4f4d\u4e13\u6ce8\u4e8e\u4e2d\u56fd\u533a\u57df\u7814\u7a76\u7684\u5b66\u672f\u52a9\u624b\u3002\u8bf7\u51c6\u786e\u7b80\u6d01\u5730\u56de\u7b54\u3002",
}


@dataclass(frozen=True)
class CaseEvaluation:
    passed: bool
    reasons: list[str]


def normalize_text(text: str, lang: str) -> str:
    cleaned = text.strip()
    if lang == "ar":
        cleaned = ARABIC_DIACRITICS.sub("", cleaned)
        cleaned = ALEF_VARIANTS.sub("\u0627", cleaned)
        cleaned = cleaned.replace("\u0629", "\u0647").replace("\u0649", "\u064a")
    return cleaned


def evaluate_response(
    answer: str,
    must_include: list[str],
    must_not_include: list[str],
    forbid_cjk: bool = True,
    lang: str = "ar",
) -> CaseEvaluation:
    reasons: list[str] = []
    cleaned = normalize_text(answer, lang=lang)
    if not cleaned:
        return CaseEvaluation(passed=False, reasons=["Empty model response"])
    for token in must_include:
        if normalize_text(token, lang=lang) not in cleaned:
            reasons.append(f"Missing required fact: {token!r}")
    for bad in must_not_include:
        if normalize_text(bad, lang=lang) in cleaned:
            reasons.append(f"Forbidden token detected: {bad!r}")
    if forbid_cjk and (cjk := CJK_PATTERN.findall(cleaned)):
        reasons.append(f"CJK leakage (Code-Switching): {cjk}")
    return CaseEvaluation(passed=len(reasons) == 0, reasons=reasons)


@app.command()
def evaluate(
    model_path: Annotated[Path, typer.Option("--model", "-m")],
    benchmark_path: Annotated[Path, typer.Option("--benchmark", "-b")],
    lang: Annotated[str, typer.Option("--lang", "-l")] = "ar",
    n_ctx: Annotated[int, typer.Option("--ctx")] = 1024,
    n_threads: Annotated[int, typer.Option("--threads")] = 2,
    n_gpu_layers: Annotated[int, typer.Option("--gpu-layers", "-ngl")] = 0,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    mlflow_uri: Annotated[str, typer.Option("--mlflow-uri")] = "http://127.0.0.1:5000",
    experiment: Annotated[str, typer.Option("--experiment")] = "area-studies-audit",
    node_tag: Annotated[str, typer.Option("--node-tag")] = "vps-shustov1-cpu",
    save_report: Annotated[Path | None, typer.Option("--report", "-o")] = None,
) -> None:
    if lang not in SYSTEM_PROMPTS:
        raise typer.BadParameter("Unsupported language. Use ar or zh.")
    raw_cases = json.loads(benchmark_path.read_text(encoding="utf-8"))
    cases = [BenchmarkCase.model_validate(item) for item in raw_cases]
    proc = psutil.Process(os.getpid())
    ram_before = round(proc.memory_info().rss / (1024 * 1024), 2)
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    t0 = time.perf_counter()
    engine = LocalLLMEngine(
        model_path=str(model_path), n_ctx=n_ctx, n_threads=n_threads, seed=seed
    )
    load_sec = round(time.perf_counter() - t0, 2)
    ram_delta = round(proc.memory_info().rss / (1024 * 1024) - ram_before, 2)
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment)
    report = [
        f"# Audit: {engine.model_name} ({lang.upper()}) | RAM +{ram_delta} MB ({size_mb} MB, {load_sec}s)\n"
    ]
    tokens, gen_sec, passed = 0, 0.0, 0
    with mlflow.start_run(run_name=f"{lang}-{engine.model_name}") as run:
        mlflow.set_tags(
            {
                "model.file": engine.model_name,
                "hardware.node": node_tag,
                "domain.language": lang,
            }
        )
        mlflow.log_params(
            {"seed": seed, "n_ctx": n_ctx, "n_gpu_layers": n_gpu_layers, "lang": lang}
        )
        mlflow.log_metrics(
            {
                "file_size_mb": size_mb,
                "load_time_sec": load_sec,
                "ram_delta_mb": ram_delta,
            }
        )
        for case in cases:
            res = engine.generate(
                prompt=case.prompt,
                system_prompt=SYSTEM_PROMPTS[lang],
                max_tokens=256,
                temperature=0.0,
            )
            ev = evaluate_response(
                res.answer,
                case.must_include,
                case.must_not_include,
                forbid_cjk=(lang == "ar"),
                lang=lang,
            )
            passed += int(ev.passed)
            tokens += res.completion_tokens
            gen_sec += res.latency_sec
            status = "PASS" if ev.passed else "FAIL"
            typer.echo(f"  -> [{case.id}] {status} ({res.end_to_end_tps} tok/s)")
            report.append(f"### [{case.id}] {case.title} — {status}\n> {res.answer}\n")
        avg_tps = round(tokens / gen_sec, 2) if gen_sec > 0 else 0.0
        pass_rate = round(passed / len(cases), 2) if cases else 0.0
        mlflow.log_metrics(
            {
                "avg_tokens_per_sec": avg_tps,
                "passed_cases": passed,
                "pass_rate": pass_rate,
            }
        )
        final_md = "\n".join(report)
        if save_report:
            save_report.parent.mkdir(parents=True, exist_ok=True)
            save_report.write_text(final_md, encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / f"audit_{lang}.md"
            p.write_text(final_md, encoding="utf-8")
            mlflow.log_artifact(str(p))
        typer.echo(
            f"Done: {passed}/{len(cases)} ({pass_rate * 100:.0f}%) | {avg_tps} tok/s | Run: {run.info.run_id}"
        )


if __name__ == "__main__":
    app()
