"""
CLI tool for configuration management
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

from rag_system.core.config import Settings, get_settings, load_settings_from_yaml


def create_config(
    output_path: str = "config.yaml", template: str = "development"
) -> None:
    """Create a new configuration file from template"""
    output_file = Path(output_path)

    if output_file.exists():
        response = input(
            f"Configuration file {output_path} already exists. Overwrite? (y/N): "
        )
        if response.lower() != "y":
            print("Configuration creation cancelled.")
            return

    # Load default settings
    settings = Settings()

    # Customize based on template
    if template == "production":
        settings.environment = "production"
        settings.debug = False
        settings.log_level = "WARNING"
        settings.api_workers = 8
    elif template == "development":
        settings.environment = "development"
        settings.debug = True
        settings.log_level = "INFO"
        settings.api_workers = 4

    # Save to YAML file
    settings.to_yaml(output_file, exclude_secrets=True)
    print(f"✅ Configuration file created: {output_path}")
    print(f"📝 Please edit the file and add your API keys")
    print(f"📚 See config.example.yaml for all available options")


def validate_config(config_path: Optional[str] = None) -> None:
    """Validate configuration file"""
    try:
        if config_path:
            settings = Settings.from_yaml(config_path)
            print(f"✅ Configuration file {config_path} is valid")
        else:
            settings = get_settings()
            print("✅ Current configuration is valid")

        # Check for common issues
        warnings = []

        # Check API keys
        if (
            not settings.get_openai_api_key()
            and settings.primary_model.provider.value == "openai"
        ):
            warnings.append(
                "⚠️  OpenAI API key not configured but OpenAI is the primary provider"
            )

        if not settings.redis.enabled:
            warnings.append(
                "⚠️  Redis caching is disabled - this may impact performance"
            )

        if settings.rag.chunk_size > 1024:
            warnings.append("⚠️  Large chunk size may impact retrieval accuracy")

        if warnings:
            print("\nWarnings:")
            for warning in warnings:
                print(f"  {warning}")

        # Show configuration summary
        print(f"\nConfiguration Summary:")
        print(f"  Environment: {settings.environment}")
        print(
            f"  Primary Model: {settings.primary_model.provider} ({settings.primary_model.model_name})"
        )
        print(f"  Vector DB: {settings.vector_db.provider}")
        print(f"  Redis Enabled: {settings.redis.enabled}")
        print(f"  Chunk Size: {settings.rag.chunk_size}")
        print(f"  Retrieval K: {settings.rag.retrieval_k}")

    except Exception as e:
        print(f"❌ Configuration validation failed: {e}")
        sys.exit(1)


def show_config(config_path: Optional[str] = None, mask_secrets: bool = True) -> None:
    """Display current configuration"""
    try:
        if config_path:
            settings = Settings.from_yaml(config_path)
        else:
            settings = get_settings()

        # Convert to dict and optionally mask secrets
        config_dict = settings.model_dump(exclude_none=True)

        if mask_secrets:
            config_dict = settings._mask_secrets(config_dict)

        # Pretty print the configuration
        import yaml

        print(
            yaml.dump(config_dict, default_flow_style=False, indent=2, sort_keys=False)
        )

    except Exception as e:
        print(f"❌ Failed to display configuration: {e}")
        sys.exit(1)


def export_config(
    output_path: str, config_path: Optional[str] = None, include_secrets: bool = False
) -> None:
    """Export current configuration to a file"""
    try:
        if config_path:
            settings = Settings.from_yaml(config_path)
        else:
            settings = get_settings()

        output_file = Path(output_path)
        settings.to_yaml(output_file, exclude_secrets=not include_secrets)

        print(f"✅ Configuration exported to: {output_path}")
        if not include_secrets:
            print("🔒 Secrets were masked in the export")

    except Exception as e:
        print(f"❌ Failed to export configuration: {e}")
        sys.exit(1)


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(description="RAG System Configuration Management")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Create command
    create_parser = subparsers.add_parser(
        "create", help="Create a new configuration file"
    )
    create_parser.add_argument(
        "--output", "-o", default="config.yaml", help="Output file path"
    )
    create_parser.add_argument(
        "--template",
        "-t",
        choices=["development", "production"],
        default="development",
        help="Configuration template",
    )

    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate configuration")
    validate_parser.add_argument("--config", "-c", help="Path to configuration file")

    # Show command
    show_parser = subparsers.add_parser("show", help="Display current configuration")
    show_parser.add_argument("--config", "-c", help="Path to configuration file")
    show_parser.add_argument(
        "--include-secrets",
        action="store_true",
        help="Include secret values (use with caution)",
    )

    # Export command
    export_parser = subparsers.add_parser("export", help="Export configuration to file")
    export_parser.add_argument("output", help="Output file path")
    export_parser.add_argument(
        "--config", "-c", help="Path to source configuration file"
    )
    export_parser.add_argument(
        "--include-secrets", action="store_true", help="Include secret values in export"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        if args.command == "create":
            create_config(args.output, args.template)
        elif args.command == "validate":
            validate_config(args.config)
        elif args.command == "show":
            show_config(args.config, not args.include_secrets)
        elif args.command == "export":
            export_config(args.output, args.config, args.include_secrets)
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Command failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
