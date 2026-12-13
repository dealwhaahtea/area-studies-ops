import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from app.config import settings
from app.engine import LocalLLMEngine

logger = logging.getLogger("area-studies-api")
engine: LocalLLMEngine | None = None

DEFAULT_ARABIC_SYSTEM_PROMPT = (
    "\u0623\u0646\u062a \u0645\u0633\u0627\u0639\u062f \u0623\u0643\u0627\u062f\u064a\u0645\u064a "
    "\u062e\u0628\u064a\u0631 \u0641\u064a \u0627\u0644\u062f\u0631\u0627\u0633\u0627\u062a "
    "\u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0648\u0627\u0644\u0634\u0631\u0642 "
    "\u0623\u0648\u0633\u0637\u064a\u0629. \u0623\u062c\u0628 \u0628\u062f\u0642\u0629 "
    "\u0648\u0648\u0636\u0648\u062d."
)


class GenerateRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Prompt in Arabic, Chinese or Russian",
    )
    system_prompt: str = Field(
        default=DEFAULT_ARABIC_SYSTEM_PROMPT,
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
    version="0.3.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, _exc: Exception
) -> JSONResponse:
    """CWE-209: hide internal stack trace and filesystem paths from clients."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal inference error"},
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
        raise HTTPException(
            status_code=503, detail="Model is still loading into memory"
        )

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
