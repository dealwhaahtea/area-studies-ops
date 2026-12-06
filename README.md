# Area Studies Ops & Area Studies Evaluation Bench

Воспроизводимый MLOps-стенд для развёртывания, аппаратного профилирования и востоковедческого аудита языковых моделей (LLM) на арабском языке.

## Методология документации
Система карточек в папке `catalog/` объединяет индустриальные стандарты AI-документации (*Model Cards* Mitchell et al., *Consumer Labels* Seifert et al. и *System FactSheets* Arnold et al.), адаптируя их под прикладные задачи гуманитариев-арабистов (историков, политологов, экономистов, филологов) в наглядном формате карточек системных требований и профильных обзоров.

## Каталог протестированных моделей

| Модель | Параметры / Сжатие | Железо (RAM / VRAM) | Скорость | Рейтинг востоковедов | Карточка |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-1.5B-Instruct** | 1.8B / `Q4_K_M` | `1272 MB` RAM (CPU) | `3.25–8.11 tok/s` | Смешанные (только RAG) | [Открыть карточку](catalog/qwen2.5-1.5b-instruct-q4_k_m.md) |

## Архитектура стенда
- **Control Plane (`docker-compose.yml`):** MLflow Tracking Server с лимитом памяти `700 MB` и SQLite backend.
- **Inference Service (`app/`):** REST API на `FastAPI` + `llama-cpp-python` с метриками для `Prometheus` (`/metrics`).
- **Audit Pipeline (`scripts/audit_model.py`):** Автоматический прогон по 5 профилям арабистов с логированием в MLflow.
- **Quality Gate (`.github/workflows/ci.yml`):** Автопроверки `ruff`, `mypy` и `pytest` в GitHub Actions.
