import time
from dataclasses import dataclass
from pathlib import Path

from llama_cpp import Llama


@dataclass(frozen=True)
class InferenceResult:
    model_name: str
    answer: str
    completion_tokens: int
    latency_sec: float
    tokens_per_sec: float


class LocalLLMEngine:
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 1024,
        n_threads: int = 2,
        seed: int = 42,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Файл модели не найден: {path}")
        self.model_name = path.name
        self.llm = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            seed=seed,
            verbose=False,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        raw_output = self.llm.create_chat_completion(
            stream=False,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        elapsed = round(time.perf_counter() - t0, 3)

        if not isinstance(raw_output, dict):
            raise TypeError(
                "Ожидался словарь ответа от llama_cpp, получен потоковый итератор"
            )

        message_content = raw_output["choices"][0]["message"].get("content") or ""
        tokens = int(raw_output["usage"]["completion_tokens"])
        tps = round(tokens / elapsed, 2) if elapsed > 0 else 0.0

        return InferenceResult(
            model_name=self.model_name,
            answer=message_content.strip(),
            completion_tokens=tokens,
            latency_sec=elapsed,
            tokens_per_sec=tps,
        )
