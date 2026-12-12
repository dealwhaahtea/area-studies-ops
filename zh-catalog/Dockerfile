FROM python:3.11-slim

WORKDIR /app

# Ставим зависимости из готовых бинарников (без компиляции C++)
RUN pip install --no-cache-dir \
    llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
    huggingface_hub \
    psutil

COPY scripts/ /app/scripts/
COPY benchmarks/ /app/benchmarks/

ENV PYTHONUNBUFFERED=1
