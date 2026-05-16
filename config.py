import os
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_api_base: str | None = Field(None, env="OPENAI_API_BASE")
    openai_model_name: str = Field("gpt-4o-mini", env="OPENAI_MODEL_NAME")
    openai_temperature: float = Field(0.0, env="OPENAI_TEMPERATURE")
    openai_max_tokens: int = Field(1000, env="OPENAI_MAX_TOKENS")
    agent_system_prompt: str = Field(
        "You are an enterprise AI agent. Provide clear, actionable answers, maintain context, and explain your reasoning.",
        env="AGENT_SYSTEM_PROMPT",
    )
    app_host: str = Field("0.0.0.0", env="APP_HOST")
    app_port: int = Field(8000, env="APP_PORT")
    log_level: str = Field("info", env="LOG_LEVEL")


settings = Settings()
