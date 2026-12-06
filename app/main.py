import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from app.config import settings
from app.engine import LocalLLMEngine

engine: LocalLLMEngine | None = None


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
    global engine
    engine = LocalLLMEngine(
        model_path=settings.model_path,
        n_ctx=settings.n_ctx,
        n_threads=settings.n_threads,
        seed=settings.seed,
    )
    yield
    engine = None


app = FastAPI(
    title="Area Studies LLM Inference Service",
    version="0.2.0",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app)


@app.get("/health")
def health() -> dict[str, str | float]:
    process = psutil.Process(os.getpid())
    ram_mb = round(process.memory_info().rss / (1024 * 1024), 2)
    return {
        "status": "ok" if engine is not None else "loading",
        "model": Path(settings.model_path).name,
        "ram_used_mb": ram_mb,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена в память")

    result = engine.generate(
        prompt=req.prompt,
        system_prompt=req.system_prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
    )
    ram_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

    return GenerateResponse(
        model=result.model_name,
        answer=result.answer,
        completion_tokens=result.completion_tokens,
        latency_sec=result.latency_sec,
        tokens_per_sec=result.tokens_per_sec,
        ram_used_mb=ram_mb,
    )
