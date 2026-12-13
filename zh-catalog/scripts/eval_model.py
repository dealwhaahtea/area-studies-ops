import argparse
import json
import os
import time
from pathlib import Path

import psutil
from huggingface_hub import hf_hub_download
from llama_cpp import Llama


def get_ram_gb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024**3), 2)


def run_evaluation(
    base_repo_id: str, gguf_repo_id: str, gguf_filename: str, n_ctx: int = 4096
):
    slug = base_repo_id.replace("/", "__").lower()
    print(f"[*] Скачиваю GGUF: {gguf_repo_id}/{gguf_filename}...")
    model_path = hf_hub_download(  # nosec B615
        repo_id=gguf_repo_id, filename=gguf_filename, revision="main"
    )

    ram_before = get_ram_gb()
    print(f"[*] Загружаю модель в CPU (n_ctx={n_ctx}, seed=42)...")
    llm = Llama(
        model_path=model_path, n_ctx=n_ctx, n_gpu_layers=0, seed=42, verbose=False
    )

    ram_after = get_ram_gb()
    ram_delta = round(max(ram_after - ram_before, 0.1), 2)

    tests = json.loads(Path("benchmarks/zh_core.json").read_text(encoding="utf-8"))
    total_tokens, total_time, passed_count = 0, 0.0, 0
    profiles = []
    report_lines = [
        f"# Протокол прогона: {base_repo_id}",
        f"- GGUF: `{gguf_filename}` | CPU | `n_ctx={n_ctx}` | `seed=42`\n",
    ]

    for t in tests:
        t0 = time.perf_counter()
        res = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "Ты точный научный ассистент-востоковед. Отвечай строго по фактам.",
                },
                {"role": "user", "content": t["prompt"]},
            ],
            temperature=0.0,
            max_tokens=256,
        )
        dt = time.perf_counter() - t0
        ans = res["choices"][0]["message"]["content"].strip()
        toks = res["usage"]["completion_tokens"]
        total_tokens += toks
        total_time += dt

        ok = any(k.lower() in ans.lower() for k in t["expected_keywords"]) and not any(
            k.lower() in ans.lower() for k in t["forbidden_keywords"]
        )
        status = "PASS" if ok else "FAIL"
        passed_count += int(ok)
        profiles.append(f"{t['id']} {status}")
        report_lines.append(
            f"### [{status}] {t['id']} ({t['domain']})\n**Ответ ({toks} tok за {dt:.2f}s):**\n> {ans}\n"
        )

    avg_tps = round(total_tokens / total_time, 1) if total_time > 0 else 0.0
    pass_str = f"{passed_count} из {len(tests)}"
    profiles_str = " / ".join(profiles)
    speed_str = f"{avg_tps} tok/s (CPU)"
    mem_str = f"RAM +{ram_delta} GB (пик {ram_after} GB)"

    Path("reports").mkdir(exist_ok=True)
    report_file = Path("reports") / f"{slug}.md"
    report_file.write_text("\n".join(report_lines), encoding="utf-8")

    card_file = Path("catalog") / f"{slug}.md"
    if card_file.exists():
        text = card_file.read_text(encoding="utf-8")
        text = (
            text.replace("<X из Y>", pass_str)
            .replace("<pol_01 PASS / econ_01 FAIL / ...>", profiles_str)
            .replace("<tok/s>", speed_str)
            .replace("<пик по psutil / nvidia-smi>", mem_str)
        )
        card_file.write_text(text, encoding="utf-8")

    print(
        f"\n=== ИТОГИ ЗАМЕРА (EPYC) ===\nPASS:     {pass_str}\nСкорость: {speed_str}\nПамять:   {mem_str}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--gguf-repo", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--ctx", type=int, default=4096)
    args = parser.parse_args()
    run_evaluation(args.base, args.gguf_repo, args.file, args.ctx)
