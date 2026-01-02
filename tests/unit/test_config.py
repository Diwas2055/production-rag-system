"""
Test configuration management
"""

import pytest
from pydantic import ValidationError

from rag_system.core.config import Settings, ModelConfig, AIProvider, Environment


class TestSettings:
    """Test Settings class"""

    def test_default_settings(self):
        """Test default settings creation"""
        settings = Settings()

        assert settings.environment == Environment.DEVELOPMENT
        assert settings.api_port == 8000
        assert settings.primary_model.provider == AIProvider.OPENAI

    def test_settings_validation(self):
        """Test settings validation"""
        # Valid settings
        settings = Settings(api_port=8080)
        assert settings.api_port == 8080

        # Invalid port
        with pytest.raises(ValidationError):
            Settings(api_port=70000)

    def test_model_config(self):
        """Test model configuration"""
        config = ModelConfig(
            provider=AIProvider.OPENAI, model_name="gpt-4", temperature=0.5
        )

        assert config.provider == AIProvider.OPENAI
        assert config.model_name == "gpt-4"
        assert config.temperature == 0.5

    def test_model_config_validation(self):
        """Test model config validation"""
        # Valid temperature
        config = ModelConfig(
            provider=AIProvider.OPENAI, model_name="gpt-4", temperature=1.0
        )
        assert config.temperature == 1.0

        # Invalid temperature
        with pytest.raises(ValidationError):
            ModelConfig(
                provider=AIProvider.OPENAI,
                model_name="gpt-4",
                temperature=3.0,  # Too high
            )

    def test_environment_detection(self):
        """Test environment detection methods"""
        dev_settings = Settings(environment=Environment.DEVELOPMENT)
        prod_settings = Settings(environment=Environment.PRODUCTION)

        assert dev_settings.is_development
        assert not dev_settings.is_production

        assert not prod_settings.is_development
        assert prod_settings.is_production
