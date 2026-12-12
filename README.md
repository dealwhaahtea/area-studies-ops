# Area Studies Ops & Evaluation Bench

> **Статус проекта:** Учебный инженерный стенд (в активном рефакторинге). Первая версия прототипа собрана при помощи AI-ассистента; кодовая база, systemd-деплой и эталонные бенчмарки переработаны для воспроизводимой оценки.

Воспроизводимый MLOps-стенд для развёртывания, аппаратного профилирования и предметного аудита языковых моделей (LLM) и датасетов для регионоведения (MENA и Китай).

## Методология документации и оценки
- **Карточки моделей (`catalog/`):** Гибрид индустриальных стандартов AI-документации (*Model Cards* Mitchell et al., *Consumer Labels* Seifert et al. и *System FactSheets* Arnold et al.), адаптированный под задачи гуманитариев-регионоведов (историков, политологов, экономистов, филологов).
- **Эталонный бенчмарк (`data/benchmarks/arabic_core.json`):** Набор контрольных кейсов с эталонными ответами (`reference`) и формальными критериями проверки (`rubric`) при зафиксированном `seed=42`.

## Каталог протестированных моделей

| Модель | Параметры / Сжатие | Железо (RAM / VRAM) | Скорость | Рейтинг востоковедов | Карточка |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-1.5B-Instruct** | 1.8B / `Q4_K_M` | `1267 MB` RAM (CPU) | `3.25–8.11 tok/s` | Смешанные (1 из 5 кейсов) | [Открыть карточку](catalog/qwen2.5-1.5b-instruct-q4_k_m.md) |
| **Qwen2.5-1.5B-Instruct (ZH)** | 1.5B / `Q4_K_M` | `1790 MB` RAM (CPU) | `4.90 tok/s` | Смешанные (3 из 4 кейсов) | [Открыть карточку](zh-catalog/catalog/qwen__qwen2.5-1.5b-instruct.md) |

| **Qwen2.5-3B-Instruct (ZH)** | 3.09B / `Q4_K_M` | `1940 MB` RAM (CPU) | `2.70 tok/s` | Смешанные (3 из 4 кейсов) | [Открыть карточку](zh-catalog/catalog/qwen__qwen2.5-3b-instruct.md) |

## Архитектура стенда
- **Inference Engine (`app/engine.py`):** Изолированная обёртка над `llama-cpp-python` с проверкой типов в рантайме (`isinstance`), фиксацией `seed` и замером скорости (`tokens/sec`).
- **REST API (`app/main.py`):** Типизированный сервис на `FastAPI` + `Pydantic` с экспортом метрик для `Prometheus` (`/metrics`).
- **Deployment (`deploy/area-studies-api.service`):** Системный юнит `systemd` с автоперезапуском и ограничением памяти `MemoryMax=1800M`.
- **Control Plane (`docker-compose.yml` + `scripts/audit_model.py`):** MLflow Tracking Server (`mem_limit: 700m`, SQLite backend) и скрипт аудита на базе официального SDK `mlflow-skinny`.
- **Quality Gate (`.github/workflows/ci.yml`):** Автопроверки `ruff`, `mypy` и `pytest` в GitHub Actions.

## Быстрый старт
```bash
# 1. Запуск MLflow
docker compose up -d

# 2. Проверка качества кода и модульные тесты
uv run ruff check scripts/ app/ tests/
uv run mypy scripts/ app/ tests/
uv run pytest -v

# 3. Прогон аудита модели (предварительно остановить API-демон для освобождения RAM)
sudo systemctl stop area-studies-api
uv run python scripts/audit_model.py
sudo systemctl start area-studies-api
```

## Документация и воспроизводимость
- [Журнал сборки и настройки инфраструктуры (Deployment Runbook)](docs/DEPLOYMENT_RUNBOOK.md)
- [Бортовой журнал изменений и статуса (LOGBOOK)](LOGBOOK.md)
