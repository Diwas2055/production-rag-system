"""
Configuration management using Pydantic Settings with YAML support and LRU caching
"""

import yaml
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Any
from functools import lru_cache
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """Application environment"""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class VectorDBProvider(str, Enum):
    """Supported vector database providers"""

    CHROMA = "chroma"
    PINECONE = "pinecone"
    WEAVIATE = "weaviate"
    QDRANT = "qdrant"


class AIProvider(str, Enum):
    """Supported AI providers"""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    AZURE = "azure"
    OLLAMA = "ollama"


class ModelConfig(BaseModel):
    """AI Model configuration"""

    provider: AIProvider
    model_name: str
    api_key: Optional[SecretStr] = None
    base_url: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)

    def get_api_key(self) -> Optional[str]:
        """Get the API key as a plain string"""
        return self.api_key.get_secret_value() if self.api_key else None


class RedisConfig(BaseModel):
    """Redis configuration"""

    host: str = "localhost"
    port: int = Field(default=6379, ge=1, le=65535)
    db: int = Field(default=0, ge=0)
    password: Optional[SecretStr] = None
    enabled: bool = True

    def get_password(self) -> Optional[str]:
        """Get the Redis password as a plain string"""
        return self.password.get_secret_value() if self.password else None


class VectorDBConfig(BaseModel):
    """Vector database configuration"""

    provider: VectorDBProvider = VectorDBProvider.CHROMA
    connection_string: Optional[SecretStr] = None
    api_key: Optional[SecretStr] = None
    environment: Optional[str] = None
    collection_name: str = "documents"

    def get_connection_string(self) -> Optional[str]:
        """Get the connection string as a plain string"""
        return (
            self.connection_string.get_secret_value()
            if self.connection_string
            else None
        )

    def get_api_key(self) -> Optional[str]:
        """Get the API key as a plain string"""
        return self.api_key.get_secret_value() if self.api_key else None


class RAGConfig(BaseModel):
    """RAG system configuration"""

    chunk_size: int = Field(default=512, ge=100, le=4096)
    chunk_overlap: int = Field(default=50, ge=0, le=500)
    retrieval_k: int = Field(default=10, ge=1, le=100)
    hybrid_search: bool = True
    use_reranking: bool = False
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 1536


class Settings(BaseSettings):
    """Application settings with YAML configuration support"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        yaml_file="config.yaml",
        yaml_file_encoding="utf-8",
    )

    # Environment
    environment: Environment = Environment.DEVELOPMENT
    debug: bool = False

    # API
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_workers: int = Field(default=4, ge=1, le=32)

    # Paths
    data_dir: Path = Path("./data")
    persist_dir: Path = Path("./chroma_db")
    log_dir: Path = Path("./logs")

    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = None

    # AI Models - Support multiple models
    primary_model: ModelConfig = Field(
        default_factory=lambda: ModelConfig(
            provider=AIProvider.OPENAI, model_name="gpt-4-turbo-preview"
        )
    )
    fallback_models: List[ModelConfig] = Field(default_factory=list)

    # OpenAI (for backward compatibility)
    openai_api_key: Optional[SecretStr] = None
    openai_model: str = "gpt-4-turbo-preview"

    # Anthropic
    anthropic_api_key: Optional[SecretStr] = None

    # Google
    google_api_key: Optional[SecretStr] = None

    # Azure
    azure_openai_endpoint: Optional[str] = None
    azure_openai_api_key: Optional[SecretStr] = None
    azure_openai_api_version: str = "2023-12-01-preview"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"

    # Redis
    redis: RedisConfig = Field(default_factory=RedisConfig)

    # Vector Database
    vector_db: VectorDBConfig = Field(default_factory=VectorDBConfig)

    # RAG Configuration
    rag: RAGConfig = Field(default_factory=RAGConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "Settings":
        """Load settings from YAML file"""
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML config file not found: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)

        return cls(**yaml_data)

    def to_yaml(self, yaml_path: str | Path, exclude_secrets: bool = True) -> None:
        """Save settings to YAML file"""
        yaml_path = Path(yaml_path)

        # Convert to dict and handle SecretStr fields
        data = self.model_dump(exclude_none=True)

        if exclude_secrets:
            # Replace secret values with placeholders
            data = self._mask_secrets(data)

        yaml_path.parent.mkdir(parents=True, exist_ok=True)

        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, indent=2, sort_keys=False)

    def _mask_secrets(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively mask secret values in configuration data"""
        if isinstance(data, dict):
            masked_data = {}
            for key, value in data.items():
                if (
                    "api_key" in key.lower()
                    or "password" in key.lower()
                    or "secret" in key.lower()
                ):
                    if value:
                        masked_data[key] = "***MASKED***"
                    else:
                        masked_data[key] = value
                elif isinstance(value, (dict, list)):
                    masked_data[key] = self._mask_secrets(value)
                else:
                    masked_data[key] = value
            return masked_data
        elif isinstance(data, list):
            return [self._mask_secrets(item) for item in data]
        else:
            return data

    def model_post_init(self, __context) -> None:
        """Post-initialization setup"""
        # Set up primary model with API keys
        if self.openai_api_key and self.primary_model.provider == AIProvider.OPENAI:
            self.primary_model.api_key = self.openai_api_key

        # Set up other provider API keys if not already set
        if self.anthropic_api_key and not self.primary_model.api_key:
            for model in self.fallback_models:
                if model.provider == AIProvider.ANTHROPIC and not model.api_key:
                    model.api_key = self.anthropic_api_key

        # Create directories
        self.data_dir.mkdir(exist_ok=True)
        self.persist_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)

    @property
    def is_production(self) -> bool:
        """Check if running in production"""
        return self.environment == Environment.PRODUCTION

    @property
    def is_development(self) -> bool:
        """Check if running in development"""
        return self.environment == Environment.DEVELOPMENT

    def get_model_config(self, provider: AIProvider) -> Optional[ModelConfig]:
        """Get model configuration for a specific provider"""
        if self.primary_model.provider == provider:
            return self.primary_model

        for model in self.fallback_models:
            if model.provider == provider:
                return model

        return None

    # Helper methods for getting API keys
    def get_openai_api_key(self) -> Optional[str]:
        """Get OpenAI API key as plain string"""
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None

    def get_anthropic_api_key(self) -> Optional[str]:
        """Get Anthropic API key as plain string"""
        return (
            self.anthropic_api_key.get_secret_value()
            if self.anthropic_api_key
            else None
        )

    def get_google_api_key(self) -> Optional[str]:
        """Get Google API key as plain string"""
        return self.google_api_key.get_secret_value() if self.google_api_key else None

    def get_azure_openai_api_key(self) -> Optional[str]:
        """Get Azure OpenAI API key as plain string"""
        return (
            self.azure_openai_api_key.get_secret_value()
            if self.azure_openai_api_key
            else None
        )


# Global settings instance with LRU cache
_settings: Optional[Settings] = None


@lru_cache(maxsize=1)
def get_settings(config_path: Optional[str] = None) -> Settings:
    """
    Get global settings instance with LRU caching for performance

    Args:
        config_path: Optional path to YAML config file. If not provided,
                    will look for config.yaml, then fall back to .env
    """
    global _settings
    if _settings is None:
        # Try to load from YAML first
        yaml_paths = [
            config_path,
            "config.yaml",
            "config.yml",
            ".config/config.yaml",
            ".config/config.yml",
        ]

        yaml_loaded = False
        for yaml_path in yaml_paths:
            if yaml_path and Path(yaml_path).exists():
                try:
                    _settings = Settings.from_yaml(yaml_path)
                    yaml_loaded = True
                    break
                except Exception as e:
                    print(f"Warning: Failed to load YAML config from {yaml_path}: {e}")
                    continue

        # Fall back to environment variables and .env file
        if not yaml_loaded:
            _settings = Settings()

    return _settings


def set_settings(settings: Settings) -> None:
    """Set global settings instance and clear cache"""
    global _settings
    _settings = settings
    # Clear the cache when settings are updated
    get_settings.cache_clear()


def load_settings_from_yaml(yaml_path: str | Path) -> Settings:
    """Load settings from YAML file and set as global settings"""
    settings = Settings.from_yaml(yaml_path)
    set_settings(settings)
    return settings


@lru_cache(maxsize=128)
def get_cached_model_config(provider: str) -> Optional[ModelConfig]:
    """Get model configuration with caching for frequently accessed providers"""
    settings = get_settings()
    provider_enum = AIProvider(provider)
    return settings.get_model_config(provider_enum)
