# Бортовой журнал: Area Studies Ops & Evaluation Bench
Репозиторий: https://github.com (ветка `main`)

---

## Инфраструктура (две машины)
1. **VPS `shustov1` (Control Plane 24/7):**
   - Железо: 2 vCPU (AMD EPYC 7763), 3.7 GiB RAM (+1.9 GiB Swap), Ubuntu 24.04 LTS, без GPU.
   - Сервисы: Docker `arabic-mlflow` (порт `5000`, `mem_limit: 700m`, SQLite, `--serve-artifacts`) + `systemd` `area-studies-api.service` (порт `8000`, `MemoryMax=1800M`).
   - Ограничение: перед запуском офлайн-аудита (`scripts/audit_model.py`) сервис `area-studies-api` нужно останавливать (`systemctl stop area-studies-api`), иначе не хватит RAM.
2. **Ноутбук (GPU Inference Node):**
   - Железо: NVIDIA RTX 4050 Laptop (6 ГБ VRAM — потолок 7B–8B в `Q4_K_M`), 15.7 ГБ RAM, Windows 11.

---

## Архитектура репозитория (текущее состояние)
- `app/engine.py` — движок `LocalLLMEngine` над `llama-cpp-python` (`seed=42`, `n_ctx=1024`, проверка типа `isinstance`).
- `app/main.py` и `app/config.py` — REST API на `FastAPI` + `Pydantic` (`/health`, `/generate`, `/metrics` для Prometheus).
- `deploy/area-studies-api.service` — юнит-файл `systemd` для автозапуска API.
- `docker-compose.yml` — конфигурация `MLflow` в Docker.
- `data/benchmarks/arabic_core.json` — 5 эталонных кейсов по арабистике (`reference`, `rubric`, `must_include`, `must_not_include`).
- `scripts/audit_model.py` — скрипт-экзаменатор на `mlflow-skinny` SDK с автоматическим скорингом фактов и детектором утечки китайских иероглифов (`[\u4e00-\u9fff]`).
- `catalog/` и `reports/` — паспорта моделей в стиле Steam и сырые логи прогонов.
- `docs/DEPLOYMENT_RUNBOOK.md` — аннотированный журнал сборки сервера с нуля.
- `tests/test_api.py` + `.github/workflows/ci.yml` — Quality Gate (`ruff`, `mypy`, `pytest`).

---

## Хронология изменений (по коммитам)
- **2026-12-06 | `3358770` — Первый прототип (MVP):** Поднят VPS (после бэкапа и удаления старого `k3s`), запущены MLflow и FastAPI, скачана `Qwen2.5-1.5B-Instruct (Q4_K_M)`, сделана первая Steam-карточка. *Минусы:* запуск через `nohup`, костыль `cast` в типах, самописный HTTP-клиент вместо SDK.
- **2026-12-06 | `ee52549` — Честное позиционирование:** После внешнего ревью удалены заявления про `Production-ready` и выдуманный рейтинг `35%`; в `README.md` добавлен статус учебного стенда в активном рефакторинге.
- **2026-12-06 | `6030aa1` — Архитектурный рефакторинг:** Вынесен `LocalLLMEngine` в `app/engine.py` (`isinstance` + `seed=42`), переход на `mlflow-skinny` SDK, фоновый `nohup` заменён на `systemd`, вопросы с эталонами вынесены в `data/benchmarks/arabic_core.json`.
- **2026-12-06 | `d5e4185` -> `682cc82` — Фикс артефактов и Runbook:** Включён `--serve-artifacts` в MLflow (чтобы отчёты не писались в корень хоста `/mlflow`), опубликован сырой лог в `reports/` и журнал сборки в `docs/DEPLOYMENT_RUNBOOK.md`.
- **2026-12-07 | `0713380` — Автоматический скоринг и CJK-детектор:** В `scripts/audit_model.py` добавлена функция `evaluate_response` (проверка фактов `PASS/FAIL` и отлов китайских токенов в арабском тексте). Итог baseline `Qwen2.5-1.5B`: **1/5 PASS (20%)**, скорость `8.21 tok/s`, расход `~1267 MB RAM`.
- **2026-12-07 | `83b2f7c` — Зелёный CI:** В `pyproject.toml` добавлено `known-third-party = ["mlflow"]` для `ruff`, после чего GitHub Actions CI полностью позеленел (21 сек).

---

- **2026-12-12 | ea0feb3 — Китайский контур (`zh-catalog/`) и сравнение 1.5B vs 3B:** В репозиторий добавлен изолированный пайплайн оценки китайских моделей (Docker + Makefile + Ansible swap 6G). Протестированы `Qwen2.5-1.5B-Instruct` и `Qwen2.5-3B-Instruct` (`Q4_K_M`, `n_ctx=4096`, `seed=42`) на 4 профильных кейсах (`zh_core.json`). Итог для 3B: **3/4 PASS (75%)**, скорость **2.7 tok/s**, расход RAM **+1.82 GB (пик 1.94 GB)**. Удвоение параметров убрало repetition loop в вэньяне (`zh_wenyan_01`), но дало регресс по фактологии в экономике (`zh_econ_01`) при падении скорости на 45%.

##
    2026-12-13 | 1bd3fce -> 5fb4511 — DevSecOps & MLSecOps Gate: Внедрены pre-commit и GitHub Actions (Gitleaks, Bandit, Trivy, ModelScan). Поймана и закрыта CRITICAL RCE CVE-2024-34359 в llama-cpp-python==0.2.62, закрыта CWE-494 (revision в hf_hub_download) и CWE-209 (скрытие stack trace и /docs в FastAPI).
    2026-12-13 | 6006180 — Server Hardening (Ansible): Настройка VPS shustov1 вынесена в infra/ansible/setup_server.yml; создан non-root пользователь mlops, проект перенесён в /opt/area-studies-ops, настроена песочница systemd, включены UFW и Fail2ban, порты 5000 и 8000 закрыты на 127.0.0.1, MLflow обновлён до v3.18.1.
    2026-12-13 | a8568ba -> 5fb4511 — Made With ML & Unified CLI: Внедрён контракт данных BenchmarkCase (app/schemas.py) и разделение тестов на tests/code/, tests/data/ и tests/model/ (исправлен эталон pol_01). Единый CLI на Typer (scripts/audit_model.py) с нормализацией арабского текста, поддержкой AR/ZH и флагом --gpu-layers для RTX 4050.

Текущий статус и следующий шаг

    Статус: DevSecOps-контур, hardening VPS shustov1 и архитектура тестов Made With ML полностью внедрены и зелёные (10/10 тестов).
    Следующий шаг: Перехожу на ноутбук с RTX 4050 (6 ГБ VRAM), настраиваю SSH-туннель до закрытого MLflow (shustov1:5000), расширяю бенчмарки и тестирую 7B–8B модели на GPU.

    2026-12-17 | feat/concurrency-and-gpu-fix — Устранён риск SegFault при параллельных запросах (threading.Lock + 429 Busy в app/engine.py и app/main.py), добавлена предварительная проверка длины токенов против n_ctx (422), прокинут n_gpu_layers для GPU-воркера, добавлены кастомные метрики Prometheus (Histogram/Gauge), усилена нормализация арабского текста (ة->ه, ى->ي), зафиксирован тег trivy-action@v0.36.0 (CVE-2026-33634). Все 11 тестов (code/data/model) зелёные.
