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

## Текущий статус и следующий шаг
- **Статус:** Базовый контур на VPS полностью закрыт и зелёный.
- **Следующий шаг:** [ЗАПОЛНИ ПЕРЕД НОВЫМ ЧАТОМ — например: «Перехожу на ноутбук с RTX 4050 (6 ГБ VRAM), хочу запустить и протестировать специализированную арабскую 7B-модель»].

---

## Как использовать этот журнал в будущем (правило 30 секунд)
1. **Когда что-то меняешь в проекте:** просто дописываешь в раздел «Хронология изменений» 3–4 строчки по формату: `Дата | хэш коммита — Что сделал и какой итог`.
2. **Когда открываешь новый чат:** скидываешь **весь этот `LOGBOOK.md`** + заполняешь последнюю строчку «Следующий шаг» (и при желании прикладываешь `git log -n 3 --oneline` с машины, на которой сидишь). Этого хватит на 100%, чтобы сразу продолжить работу без потери контекста.

    2026-12-13 | feat/devsecops-gate — Внедрён двухэшелонный DevSecOps & MLSecOps контур (pre-commit + GitHub Actions): добавлены Gitleaks (поиск секретов, генерация SARIF), Bandit (SAST Python, закрыта CWE-494 через pinning revision в hf_hub_download), Trivy (SCA зависимостей uv.lock) и ModelScan (аудит ML-артефактов). Пайплайн в бою поймал и заблокировал критическую RCE-уязвимость CVE-2024-34359 (CVSS 9.8) в llama-cpp-python==0.2.62; зависимость обновлена до безопасной версии, CI полностью зелёный (27 сек).

    2026-12-13 | feat/server-hardening — Выполнен Server & Network Hardening VPS shustov1 через идемпотентный Ansible-плейбук (infra/ansible/setup_server.yml): создан непривилегированный системный пользователь mlops, проект перенесён в /opt/area-studies-ops, настроена песочница systemd (ProtectSystem=strict, NoNewPrivileges=true), включены UFW и Fail2ban. Порты MLflow (5000) и FastAPI (8000) переведены с 0.0.0.0 на 127.0.0.1, сервер MLflow обновлён до v3.18.1 для синхронизации с клиентом.

    2026-12-13 | feat/mwm-triple-tests — Внедрена архитектура тестирования по методологии Made With ML (Goku Mohandas): единый контракт данных BenchmarkCase (Pydantic v2 с AliasChoices для унификации AR и ZH схем) и разделение тестов на tests/code/ (API), tests/data/ (валидация схем и уникальности бенчмарков) и tests/model/ (инвариантные и регрессионные тесты качества, обнаружен и исправлен дефект эталона pol_01).

    2026-12-13 | feat/api-cwe209-hardening — Закрыта уязвимость CWE-209 (Information Disclosure) в FastAPI (app/main.py): добавлен глобальный перехватчик необработанных исключений (возвращает обезличенный 500 Internal inference error без stack trace и путей ФС), отключены публичные /docs и /redoc, добавлен модульный тест test_internal_error_hides_stacktrace (10/10 тестов зелёные).

    2026-12-13 | feat/api-hardening-and-typer — Добавлена защита CWE-209 в FastAPI (скрытие stack trace и /docs), внедрён единый CLI-движок оценки scripts/audit_model.py на базе Typer с поддержкой AR/ZH, нормализацией арабской диакритики/алифов и флагами для GPU-воркера (--gpu-layers, --node-tag, --mlflow-uri).
    2026-12-13 | feat/gpu-offload-support — Добавлена поддержка параметра n_gpu_layers (-ngl) в LocalLLMEngine и CLI audit_model.py для выгрузки слоёв модели на RTX 4050 ноутбука; обновлена строка «Следующий шаг»: переход на ноутбук (Windows 11 + RTX 4050) для настройки SSH-туннеля к MLflow (shustov1:5000) и прогона 7B–8B моделей.
