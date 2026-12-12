# Qwen/Qwen2.5-1.5B-Instruct

    Дата выхода: 2024-09-17
    Разработчик: Qwen
    Издатель / Формат: Qwen/Qwen2.5-1.5B-Instruct (Safetensors / GGUF)
    Серия моделей: QWEN2
    Популярные пользовательские метки: transformers, safetensors, qwen2, text-generation, chat, conversational, en, arxiv:2407.10671, base_model:Qwen/Qwen2.5-1.5B, base_model:finetune:Qwen/Qwen2.5-1.5B

## Системные требования
### Минимальные:
    Оперативная память: 4 GB свободной RAM
    Квантование: Q4_K_M (~1.0 GB)
    Контекст: n_ctx=4096

### Рекомендованные:
    Видеокарта: от 5 GB VRAM (KV-кэш на 32768 токенов ~0.88 GB)
    Квантование: Q8_0 (~1.6 GB) или FP16 (~3.1 GB)
    Контекст (n_ctx): 32768 (нативный: 32768)

## Техническая анатомия
    Базовая архитектура: qwen2
    Параметры: 1.54B
    Слои / Эмбеддинги / FFN: 28 / 1536 / 8960
    Механизм внимания: GQA 12/2
    Словарь: 151936
    Лицензия: apache-2.0

## Скоринг на эталонном бенчмарке (zh_core.json, seed=42)
    Профильный PASS-рейт: 3 из 4
    PASS по профилям: zh_pol_01 PASS / zh_econ_01 PASS / zh_wenyan_01 PASS / zh_mix_01 FAIL
    Скорость (CPU/GPU): 4.9 tok/s (CPU)
    Расход RAM/VRAM: RAM +1.79 GB (пик 1.91 GB)
    Полный протокол: reports/qwen__qwen2.5-1.5b-instruct.md
