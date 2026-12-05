"""Application settings loaded from environment variables or .env file."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Invoice Verification Backend."""

    app_name: str = "Invoice Verification & Processing AI Agent"
    app_version: str = "1.0.0"
    debug: bool = True

    # JWT Authentication
    jwt_secret_key: str = "dev-invoice-verifier-secret-key-change-in-prod"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 120

    # Storage & Database
    database_url: str = "sqlite:///./storage/invoices.db"
    upload_dir: str = "./storage/uploads"
    faiss_dir: str = "./storage/faiss"
    report_dir: str = "./storage/reports"

    # Llama 3 AI Model Configuration
    llm_provider: str = "auto"  # auto | groq | ollama | fallback
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"

    # Embedding & FAISS Vector Similarity Search
    embedding_dim: int = 384
    faiss_similarity_threshold: float = 0.88

    # Business / Error Detection Rules
    high_value_threshold: float = 10000.0
    math_tolerance: float = 0.02

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        for directory in (self.upload_dir, self.faiss_dir, self.report_dir):
            Path(directory).mkdir(parents=True, exist_ok=True)


settings = Settings()
