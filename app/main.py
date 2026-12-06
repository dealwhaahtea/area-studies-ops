import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import psutil
from fastapi import FastAPI, HTTPException
from llama_cpp import Llama
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from app.config import settings

llm_instance: Llama | None = None


class GenerateRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Запрос на арабском или русском языке",
    )
    system_prompt: str = Field(
        default="أنت مساعد أكاديمي خبير في الدراسات العربية والشرق أوسطية. أجب بدقة ووضوح.",
        max_length=1000,
    )
    max_tokens: int = Field(default=settings.max_tokens_default, ge=16, le=512)
    temperature: float = Field(default=settings.temperature_default, ge=0.0, le=1.5)


class GenerateResponse(BaseModel):
    model: str
    answer: str
    completion_tokens: int
    latency_sec: float
    tokens_per_sec: float
    ram_used_mb: float


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    global llm_instance
    model_file = Path(settings.model_path)
    if not model_file.exists():
        raise RuntimeError(f"Файл модели не найден: {model_file}")
    llm_instance = Llama(
        model_path=str(model_file),
        n_ctx=settings.n_ctx,
        n_threads=settings.n_threads,
        verbose=False,
    )
    yield
    llm_instance = None


app = FastAPI(
    title="Arabic LLM Area Studies Inference Service",
    version="0.1.0",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app)


@app.get("/health")
def health() -> dict[str, str | float]:
    process = psutil.Process(os.getpid())
    ram_mb = round(process.memory_info().rss / (1024 * 1024), 2)
    return {
        "status": "ok" if llm_instance is not None else "loading",
        "model": Path(settings.model_path).name,
        "ram_used_mb": ram_mb,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    if llm_instance is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена в память")

    t0 = time.perf_counter()
    output = cast(
        dict[str, Any],
        llm_instance.create_chat_completion(
            stream=False,
            messages=[
                {"role": "system", "content": req.system_prompt},
                {"role": "user", "content": req.prompt},
            ],
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        ),
    )
    elapsed = round(time.perf_counter() - t0, 3)
    answer = (output["choices"][0]["message"]["content"] or "").strip()
    tokens = int(output["usage"]["completion_tokens"])
    tps = round(tokens / elapsed, 2) if elapsed > 0 else 0.0
    ram_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

    return GenerateResponse(
        model=Path(settings.model_path).name,
        answer=answer,
        completion_tokens=tokens,
        latency_sec=elapsed,
        tokens_per_sec=tps,
        ram_used_mb=ram_mb,
    )
