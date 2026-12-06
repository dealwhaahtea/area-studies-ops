# Deployment & Architecture Runbook (`shustov1` VPS)

Чистый воспроизводимый журнал сборки и настройки MLOps-стенда на Ubuntu 24.04 LTS (`2 vCPU AMD EPYC 7763`, `3.7 GiB RAM`, без GPU).

---

## 1. Аудит ресурсов и очистка среды от старых сервисов

```bash
# Проверка доступной RAM и нагрузки работающих контейнеров
free -h && docker stats --no-stream

# Инспекция подов в legacy-кластере k3s перед удалением
kubectl get pods -A

# Экспорт всех манифестов и конфигураций кластера в сжатый архив перед деинсталляцией
mkdir -p ~/k3s-backup && \
kubectl get all,cm,secret,ingress,pvc -n default -o yaml > ~/k3s-backup/default-namespace.yaml && \
kubectl get all,cm,secret,ingress -n cert-manager -o yaml > ~/k3s-backup/cert-manager-namespace.yaml && \
cp -r /var/lib/rancher/k3s/server/manifests ~/k3s-backup/server-manifests 2>/dev/null || true && \
tar -czvf ~/k3s-backup-2026-12-06.tar.gz -C ~ k3s-backup && \
rm -rf ~/k3s-backup

# Штатное удаление k3s и проверка освободившейся оперативной памяти (выросла с 685 MiB до 2.8 GiB)
/usr/local/bin/k3s-uninstall.sh && free -h
```

---

## 2. Развёртывание Control Plane (MLflow Tracking Server)

Запуск MLflow в Docker с жёстким лимитом памяти (`700m`), локальной базой SQLite (вместо отдельных инстансов Postgres/MinIO для экономии RAM) и включённым HTTP-проксированием артефактов (`--serve-artifacts`, чтобы клиент `mlflow-skinny` на хосте не пытался писать файлы в корневую директорию `/mlflow` вне контейнера).

```bash
cd ~/arabic-llm-ops && mkdir -p mlflow/data mlflow/artifacts

# Конфигурация docker-compose.yml:
# --workers 1               -> предотвращает форк 4 процессов Gunicorn (экономит ~400 MB RAM)
# --serve-artifacts         -> проксирует загрузку артефактов через HTTP-сервер MLflow
# --artifacts-destination   -> физический путь внутри контейнера, примонтированный в ./mlflow/artifacts
# mem_limit: 700m           -> жёсткий лимит cgroups для защиты от OOM Killer
docker compose up -d

# Проверка доступности REST API сервера трекинга
curl -s http://localhost:5000/health
```

---

## 3. Загрузка квантованной модели и инспекция метаданных GGUF

```bash
# Загрузка весов Qwen2.5-1.5B-Instruct (4-битное квантование Q4_K_M, 1065.56 MB) в локальный каталог
.venv/bin/python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='Qwen/Qwen2.5-1.5B-Instruct-GGUF', filename='qwen2.5-1.5b-instruct-q4_k_m.gguf', local_dir='./models'))"

# Чтение бинарного заголовка GGUF без загрузки тензоров в RAM (vocab_only=True):
# извлечение архитектуры (qwen2), числа слоёв (28), параметров GQA (12/2), размера словаря (151646) и шаблона чата
.venv/bin/python -c "
from llama_cpp import Llama
m = Llama('models/qwen2.5-1.5b-instruct-q4_k_m.gguf', vocab_only=True, verbose=False)
for k, v in sorted(m.metadata.items()):
    if not k.startswith('tokenizer.ggml.tokens'):
        print(f'{k}: {v[:120] if len(str(v)) > 120 else v}')
"
```

---

## 4. Управление зависимостями и Quality Gate

```bash
# Установка легковесного клиента MLflow без тяжёлых server/analytics зависимостей (pandas/pyarrow)
uv add mlflow-skinny

# Статический анализ стиля/импортов (ruff), проверка типов (mypy) и модульные тесты с моками (pytest)
.venv/bin/ruff check scripts/ app/ tests/
.venv/bin/mypy scripts/ app/ tests/
.venv/bin/pytest -v
```

---

## 5. Настройка системного демона (`systemd`) для Inference API

Перевод FastAPI-сервиса из фонового процесса под управление `systemd` с контролем памяти на уровне ядра Linux (`MemoryMax=1800M`) и автоматическим перезапуском при сбое.

```bash
# Копирование unit-файла в системную директорию systemd
cp deploy/area-studies-api.service /etc/systemd/system/area-studies-api.service

# Перечитывание конфигурации демонов, включение автозапуска и немедленный старт службы
systemctl daemon-reload
systemctl enable --now area-studies-api.service

# Проверка статуса процесса, потребления памяти cgroup и эндпоинта здоровья
systemctl status area-studies-api.service --no-pager
curl -s http://localhost:8000/health
```

---

## 6. Выполнение воспроизводимого офлайн-аудита (`seed=42`)

На сервере с `3.7 GiB` RAM одновременная работа API-демона (`~1.27 GiB`) и загрузка второй копии модели в скрипте аудита (`+1.2 GiB`) приводит к вытеснению в Swap. Поэтому перед запуском аудита демон штатно останавливается.

```bash
# 1. Остановка онлайн-сервиса для высвобождения RAM
systemctl stop area-studies-api

# 2. Запуск скрипта оценки по эталонному датасету data/benchmarks/arabic_core.json
.venv/bin/python scripts/audit_model.py

# 3. Возврат онлайн-сервиса в работу
systemctl start area-studies-api
```
