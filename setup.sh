#!/bin/bash

# Production RAG System Setup Script with UV Package Manager
# This script sets up the entire RAG system from scratch (IDEMPOTENT)

set -e  # Exit on error

echo "================================================================================"
echo "🚀 Production RAG System Setup (UV Package Manager)"
echo "================================================================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

# Function to check if a command exists
command_exists() {
    command -v "$1" &> /dev/null
}

# Check if running in project root
if [ ! -f "pyproject.toml" ]; then
    print_error "pyproject.toml not found. This script should be run from the project root."
    exit 1
fi

# Check Python version
echo "📋 Step 1: Checking prerequisites..."
if ! command_exists python3; then
    print_error "Python 3 is not installed"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
print_success "Python $PYTHON_VERSION found"

# Check/Install UV
echo ""
echo "📦 Step 2: Checking UV package manager..."
if ! command_exists uv; then
    print_warning "UV not found. Installing UV..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
    
    if command_exists uv; then
        print_success "UV installed successfully"
    else
        print_error "Failed to install UV"
        exit 1
    fi
else
    print_success "UV found"
fi

# Initialize project with UV
echo ""
echo "🔧 Step 3: Initializing project with UV..."

# Create virtual environment with UV (idempotent)
if [ ! -d ".venv" ]; then
    uv venv
    print_success "Virtual environment created with UV"
else
    print_info "Virtual environment already exists"
fi

# Activate virtual environment
source .venv/bin/activate
print_success "Virtual environment activated"

# Install core dependencies (idempotent)
echo ""
echo "📚 Step 4: Installing core dependencies..."
if uv pip install -e . --quiet; then
    print_success "Core dependencies installed"
else
    print_warning "Dependencies already up to date"
fi

# Optional dependencies
echo ""
print_info "Available optional dependency groups:"
print_info "  - openai: OpenAI models"
print_info "  - anthropic: Anthropic models"
print_info "  - documents: Document processing"
print_info "  - chroma: ChromaDB vector store"
print_info "  - pinecone: Pinecone vector store"
print_info "  - redis: Redis caching"
print_info "  - dev: Development tools"
echo ""

# Check for non-interactive mode
if [ "$1" = "--all" ] || [ "$1" = "-a" ]; then
    print_info "Installing all optional dependencies..."
    uv pip install -e ".[openai,anthropic,documents,chroma,redis,dev]" --quiet
    print_success "All optional dependencies installed"
elif [ "$1" = "--minimal" ] || [ "$1" = "-m" ]; then
    print_info "Minimal installation - skipping optional dependencies"
else
    # Interactive mode
    read -p "Install OpenAI support? (recommended) (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        if uv pip install -e ".[openai]" --quiet; then
            print_success "OpenAI support installed"
        else
            print_info "OpenAI support already installed"
        fi
    fi

    read -p "Install Anthropic support? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        if uv pip install -e ".[anthropic]" --quiet; then
            print_success "Anthropic support installed"
        else
            print_info "Anthropic support already installed"
        fi
    fi

    read -p "Install document processing? (recommended) (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        if uv pip install -e ".[documents]" --quiet; then
            print_success "Document processing installed"
        else
            print_info "Document processing already installed"
        fi
    fi

    read -p "Install ChromaDB? (recommended for local development) (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        if uv pip install -e ".[chroma]" --quiet; then
            print_success "ChromaDB installed"
        else
            print_info "ChromaDB already installed"
        fi
    fi

    read -p "Install Redis caching? (recommended) (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        if uv pip install -e ".[redis]" --quiet; then
            print_success "Redis caching installed"
            print_info "Remember to install and start Redis server:"
            print_info "  macOS: brew install redis && redis-server"
            print_info "  Ubuntu: sudo apt-get install redis-server && redis-server"
            print_info "  Docker: docker run -d -p 6379:6379 redis:latest"
        else
            print_info "Redis caching already installed"
        fi
    fi

    read -p "Install development tools? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        if uv pip install -e ".[dev]" --quiet; then
            print_success "Development tools installed"
        else
            print_info "Development tools already installed"
        fi
    fi
fi

# Create directory structure (idempotent)
echo ""
echo "📁 Step 5: Creating directory structure..."
mkdir -p data logs
if [ ! -f "data/.gitkeep" ]; then
    touch data/.gitkeep
fi
print_success "Directories created"

# Create config.yaml file
echo ""
echo "🔑 Step 6: Setting up YAML configuration..."
if [ -f "config.yaml" ]; then
    print_warning "config.yaml file already exists"
else
    cat > config.yaml << 'EOF'
# RAG System Configuration
# Copy from config.example.yaml and customize as needed

# Environment
environment: development
debug: true
log_level: INFO
log_file: ./logs/rag_system.log

# API Server
api_host: "0.0.0.0"
api_port: 8000
api_workers: 4

# Paths
data_dir: "./data"
persist_dir: "./chroma_db"
log_dir: "./logs"

# Primary AI Model
primary_model:
  provider: openai
  model_name: gpt-4-turbo-preview
  api_key: "your-openai-api-key-here"
  temperature: 0.0

# Legacy API Keys (for backward compatibility)
openai_api_key: "your-openai-api-key-here"
anthropic_api_key: "your-anthropic-api-key-here"
google_api_key: "your-google-api-key-here"

# Vector Database
vector_db:
  provider: chroma
  collection_name: documents

# Redis Caching
redis:
  host: localhost
  port: 6379
  db: 0
  enabled: true

# RAG Configuration
rag:
  chunk_size: 512
  chunk_overlap: 50
  retrieval_k: 10
  hybrid_search: true
  use_reranking: false
  embedding_model: text-embedding-3-large
  embedding_dimensions: 1536
EOF
    print_success "config.yaml file created"
    print_warning "Please edit config.yaml and add your API keys"
fi

# Create sample documents
echo ""
echo "📄 Step 7: Creating sample documents..."
if [ ! -f "data/sample_doc.txt" ]; then
    cat > data/sample_doc.txt << 'EOF'
Sample Product Documentation

Our product offers the following features:
- Enterprise-grade security with AES-256 encryption
- 99.9% uptime SLA
- 24/7 customer support
- RESTful API access
- Comprehensive analytics dashboard

Pricing:
- Starter: $49/month
- Professional: $199/month
- Enterprise: Custom pricing

We are SOC 2 Type II certified and GDPR compliant.

Note: We do NOT support quantum encryption as this technology 
is not yet commercially viable.
EOF
    print_success "Sample document created in data/"
else
    print_warning "Sample documents already exist"
fi

# Create .gitignore
echo ""
echo "🚫 Step 8: Creating .gitignore..."
if [ ! -f ".gitignore" ]; then
    cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python

# Virtual environments
.venv/
venv/
env/
ENV/

# Configuration files with secrets
config.yaml
config.yml
.env
.env.local

# Vector DB
chroma_db/
*.db

# Logs
logs/
*.log

# Data
data/
!data/.gitkeep

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Testing
.pytest_cache/
.coverage
htmlcov/

# UV
.uv_cache/

# Build
build/
dist/
*.egg-info/
EOF
    print_success ".gitignore created"
fi

# Final instructions
echo ""
echo "================================================================================"
print_success "Setup Complete! 🎉"
echo "================================================================================"
echo ""
print_info "Usage modes:"
echo "  ./setup.sh          # Interactive mode"
echo "  ./setup.sh --all     # Install all dependencies"
echo "  ./setup.sh --minimal # Core dependencies only"
echo ""
print_info "Next steps:"
echo ""
echo "1. Configure your API keys:"
echo "   Edit config.yaml and add your API keys"
echo "   See config.example.yaml for all available options"
echo ""
echo "2. Add your documents:"
echo "   Copy PDF, TXT, or DOCX files to the ./data directory"
echo ""
echo "3. Run the API server:"
echo "   uv run rag-server"
echo "   Then visit http://localhost:8000/docs"
echo ""
echo "4. Run tests:"
echo "   uv run pytest"
echo ""
echo "5. Configuration management:"
echo "   rag-config create          # Create new config.yaml"
echo "   rag-config validate        # Validate configuration"
echo "   rag-config show            # Display current config"
echo ""
echo "6. Development commands:"
echo "   uv run pytest --cov=src  # Run tests with coverage"
echo "   uv run black src tests    # Format code"
echo "   uv run mypy src          # Type checking"
echo ""
echo "📚 Documentation: Check README.md for full details"
echo "🔧 Configuration: See config.example.yaml for all options"
echo ""
echo "================================================================================"

# Deactivate virtual environment reminder
echo ""
print_warning "To activate the virtual environment in future sessions:"
echo "   source .venv/bin/activate"
echo ""
print_info "Or use UV commands directly:"
echo "   uv run <command>"
echo ""