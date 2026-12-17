from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_path: str = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    n_ctx: int = 1024
    n_threads: int = 2
    n_gpu_layers: int = 0
    seed: int = 42
    max_tokens_default: int = 256
    temperature_default: float = 0.0
    api_key: str = ""

    model_config = SettingsConfigDict(
        env_prefix="ARABIC_LLM_", env_file=".env", extra="ignore"
    )


settings = Settings()
