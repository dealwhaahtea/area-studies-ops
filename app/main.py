import logging
import os
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from app.config import settings
from app.engine import ContextLimitExceededError, EngineBusyError, LocalLLMEngine

logger = logging.getLogger("area-studies-api")
engine: LocalLLMEngine | None = None

LLM_TPS = Histogram(
    "llm_generation_tokens_per_second",
    "End-to-end generation speed in tokens/sec",
    buckets=[1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0],
)
LLM_RAM_MB = Gauge("llm_process_ram_mb", "Current RSS memory usage in MB")
DEFAULT_SYSTEM_PROMPT = (
    "You are an academic assistant for Middle Eastern and Chinese Area Studies. "
    "Answer accurately, concisely, and in the language of the user prompt."
)


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if not settings.api_key:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT, max_length=1000)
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
        n_gpu_layers=settings.n_gpu_layers,
    )
    yield
    engine = None


app = FastAPI(
    title="Area Studies LLM Inference Service",
    version="0.4.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, _exc: Exception
) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal inference error"})


Instrumentator().instrument(app).expose(app)


@app.get("/health")
def health() -> dict[str, str | float]:
    ram_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    LLM_RAM_MB.set(ram_mb)
    return {
        "status": "ok" if engine is not None else "loading",
        "model": Path(settings.model_path).name,
        "ram_used_mb": ram_mb,
    }


@app.post(
    "/generate", response_model=GenerateResponse, dependencies=[Depends(verify_api_key)]
)
def generate(req: GenerateRequest) -> GenerateResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is still loading")
    try:
        result = engine.generate(
            prompt=req.prompt,
            system_prompt=req.system_prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            wait_for_lock=False,
        )
    except EngineBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ContextLimitExceededError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    ram_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    LLM_TPS.observe(result.end_to_end_tps)
    LLM_RAM_MB.set(ram_mb)

    return GenerateResponse(
        model=result.model_name,
        answer=result.answer,
        completion_tokens=result.completion_tokens,
        latency_sec=result.latency_sec,
        tokens_per_sec=result.end_to_end_tps,
        ram_used_mb=ram_mb,
    )
