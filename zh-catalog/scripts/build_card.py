import argparse
import json
import math
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

api = HfApi()


def safe_download_json(repo_id: str, filename: str) -> dict:
    try:
        path = hf_hub_download(repo_id=repo_id, filename=filename, revision="main")  # nosec B615
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def estimate_params_billions(cfg: dict, safetensors_meta: dict | None) -> float:
    if safetensors_meta and "total" in safetensors_meta:
        return round(safetensors_meta["total"] / 1e9, 2)
    h = cfg.get("hidden_size", 0)
    layers = cfg.get("num_hidden_layers", 0)
    ffn = cfg.get("intermediate_size", 0)
    vocab = cfg.get("vocab_size", 0)
    if h and layers and ffn:
        params = layers * (4 * (h**2) + 3 * h * ffn) + 2 * vocab * h
        return round(params / 1e9, 2)
    return 0.0


def calculate_hardware(params_b: float, cfg: dict) -> dict:
    gb_q4 = round(params_b * 0.62, 1)
    gb_q8 = round(params_b * 1.05, 1)
    gb_fp16 = round(params_b * 2.0, 1)

    layers = cfg.get("num_hidden_layers", 32)
    hidden = cfg.get("hidden_size", 4096)
    q_heads = cfg.get("num_attention_heads", 32)
    kv_heads = cfg.get("num_key_value_heads", q_heads)
    head_dim = cfg.get("head_dim", hidden // q_heads if q_heads else 128)
    n_ctx_native = cfg.get("max_position_embeddings", 8192)

    eval_ctx = min(n_ctx_native, 32768)
    kv_bytes_per_token = 2 * layers * kv_heads * head_dim * 2
    kv_gb_min = round((kv_bytes_per_token * 4096) / (1024**3), 2)
    kv_gb_rec = round((kv_bytes_per_token * eval_ctx) / (1024**3), 2)
    overhead = 1.8

    min_ram = max(math.ceil(gb_q4 + kv_gb_min + overhead), 4)
    rec_vram = math.ceil(gb_q8 + kv_gb_rec + overhead)

    return {
        "gb_q4": gb_q4,
        "gb_q8": gb_q8,
        "gb_fp16": gb_fp16,
        "min_ram": min_ram,
        "rec_vram": rec_vram,
        "n_ctx_native": n_ctx_native,
        "eval_ctx": eval_ctx,
        "kv_gb_rec": kv_gb_rec,
    }


def generate_card(repo_id: str, output_dir: str = "catalog"):
    print(f"[*] Инспектирую {repo_id}...")
    info = api.model_info(repo_id)
    cfg = safe_download_json(repo_id, "config.json")
    tok_cfg = safe_download_json(repo_id, "tokenizer_config.json")
    tokenizer_cls = tok_cfg.get("tokenizer_class", "unknown")
    _ = tokenizer_cls  # используется для будущей детализации токенизатора

    created_at = (
        info.created_at.strftime("%Y-%m-%d") if info.created_at else "Неизвестно"
    )
    author = info.author or repo_id.split("/")[0]
    tags = ", ".join(info.tags[:10]) if info.tags else "нет"
    license_tag = next(
        (
            t.replace("license:", "")
            for t in (info.tags or [])
            if t.startswith("license:")
        ),
        "не указана",
    )

    arch = cfg.get("model_type", "unknown")
    params_b = estimate_params_billions(cfg, getattr(info, "safetensors", None))
    layers = cfg.get("num_hidden_layers", "?")
    hidden = cfg.get("hidden_size", "?")
    ffn = cfg.get("intermediate_size", "?")
    q_heads = cfg.get("num_attention_heads", "?")
    kv_heads = cfg.get("num_key_value_heads", q_heads)
    attn_type = (
        f"GQA {q_heads}/{kv_heads}"
        if q_heads != kv_heads
        else f"MHA {q_heads}/{kv_heads}"
    )
    vocab_size = cfg.get("vocab_size", "?")

    hw = calculate_hardware(params_b, cfg)
    slug = repo_id.replace("/", "__").lower()

    md_content = f"""# {repo_id}

    Дата выхода: {created_at}
    Разработчик: {author}
    Издатель / Формат: {repo_id} (Safetensors / GGUF)
    Серия моделей: {arch.upper()}
    Популярные пользовательские метки: {tags}

## Системные требования
### Минимальные:
    Оперативная память: {hw["min_ram"]} GB свободной RAM
    Квантование: Q4_K_M (~{hw["gb_q4"]} GB)
    Контекст: n_ctx=4096

### Рекомендованные:
    Видеокарта: от {hw["rec_vram"]} GB VRAM (KV-кэш на {hw["eval_ctx"]} токенов ~{hw["kv_gb_rec"]} GB)
    Квантование: Q8_0 (~{hw["gb_q8"]} GB) или FP16 (~{hw["gb_fp16"]} GB)
    Контекст (n_ctx): {hw["eval_ctx"]} (нативный: {hw["n_ctx_native"]})

## Техническая анатомия
    Базовая архитектура: {arch}
    Параметры: {params_b}B
    Слои / Эмбеддинги / FFN: {layers} / {hidden} / {ffn}
    Механизм внимания: {attn_type}
    Словарь: {vocab_size}
    Лицензия: {license_tag}

## Скоринг на эталонном бенчмарке (zh_core.json, seed=42)
    Профильный PASS-рейт: <X из Y>
    PASS по профилям: <pol_01 PASS / econ_01 FAIL / ...>
    Скорость (CPU/GPU): <tok/s>
    Расход RAM/VRAM: <пик по psutil / nvidia-smi>
    Полный протокол: reports/{slug}.md
"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_file = Path(output_dir) / f"{slug}.md"
    out_file.write_text(md_content, encoding="utf-8")
    print(f"[+] Карточка сохранена: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    generate_card(args.repo)
