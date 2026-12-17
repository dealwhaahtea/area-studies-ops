import threading
import time
from dataclasses import dataclass
from pathlib import Path

from llama_cpp import Llama


@dataclass(frozen=True)
class InferenceResult:
    model_name: str
    answer: str
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    end_to_end_tps: float


class ContextLimitExceededError(ValueError):
    """Prompt + max_tokens exceed n_ctx."""


class EngineBusyError(RuntimeError):
    """Inference engine is busy."""


class LocalLLMEngine:
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 1024,
        n_threads: int = 2,
        seed: int = 42,
        n_gpu_layers: int = 0,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        self.model_name = path.name
        self.n_ctx = n_ctx
        self.seed = seed
        self._lock = threading.Lock()
        self.llm = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            seed=seed,
            verbose=False,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        temperature: float,
        wait_for_lock: bool = True,
    ) -> InferenceResult:
        if not self._lock.acquire(blocking=wait_for_lock):
            raise EngineBusyError("Inference server is busy, try again later")
        try:
            prompt_tokens = len(
                self.llm.tokenize(f"{system_prompt}\n{prompt}".encode())
            )
            if prompt_tokens + max_tokens > self.n_ctx:
                raise ContextLimitExceededError(
                    f"Prompt ({prompt_tokens}) + max_tokens ({max_tokens}) > n_ctx ({self.n_ctx})"
                )
            t0 = time.perf_counter()
            raw_output = self.llm.create_chat_completion(
                stream=False,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                seed=self.seed,
            )
            elapsed = time.perf_counter() - t0
            if not isinstance(raw_output, dict):
                raise TypeError("Expected dict response from llama_cpp")
            content = raw_output["choices"][0]["message"].get("content") or ""
            comp_tokens = int(raw_output["usage"]["completion_tokens"])
            tps = round(comp_tokens / elapsed, 2) if elapsed > 0 else 0.0
            return InferenceResult(
                model_name=self.model_name,
                answer=content.strip(),
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                latency_sec=round(elapsed, 3),
                end_to_end_tps=tps,
            )
        finally:
            self._lock.release()
