#!/bin/bash

# Vestr RAG System - Automated Setup Script
# This script automates the entire setup process from the README

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print functions
print_header() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_info() {
    echo -e "${BLUE}ℹ${NC} $1"
}

# Detect OS
detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        OS="linux"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        OS="macos"
    else
        print_error "Unsupported OS: $OSTYPE"
        exit 1
    fi
    print_info "Detected OS: $OS"
}

# Check Python version
check_python() {
    print_header "Checking Python Version"

    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 is not installed"
        exit 1
    fi

    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)

    if [ "$PYTHON_MAJOR" -lt 3 ] || { [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 10 ]; }; then
        print_error "Python 3.10+ required, found: $PYTHON_VERSION"
        exit 1
    fi

    print_success "Python $PYTHON_VERSION found"
}

# Install Ollama
install_ollama() {
    print_header "Installing Ollama"

    if command -v ollama &> /dev/null; then
        print_success "Ollama already installed"
        return
    fi

    print_info "Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh

    if command -v ollama &> /dev/null; then
        print_success "Ollama installed successfully"
    else
        print_error "Failed to install Ollama"
        exit 1
    fi
}

# Start Ollama server
start_ollama() {
    print_header "Starting Ollama Server"

    # Check if Ollama is already running
    if curl -s http://localhost:11434 &> /dev/null; then
        print_success "Ollama server already running"
        return
    fi

    print_info "Starting Ollama server in background..."

    # Start Ollama in background
    if [[ "$OS" == "macos" ]]; then
        # On macOS, Ollama runs as an app
        open -a Ollama 2>/dev/null || ollama serve &> /tmp/ollama.log &
    else
        # On Linux, run as background process
        ollama serve &> /tmp/ollama.log &
    fi

    # Wait for server to start
    print_info "Waiting for Ollama server to start..."
    for i in {1..30}; do
        if curl -s http://localhost:11434 &> /dev/null; then
            print_success "Ollama server started"
            return
        fi
        sleep 1
    done

    print_error "Ollama server failed to start"
    print_info "Check logs at: /tmp/ollama.log"
    exit 1
}

# Pull Ollama models
pull_models() {
    print_header "Pulling Ollama Models"

    MODELS=("llama3.2" "nomic-embed-text")

    for model in "${MODELS[@]}"; do
        print_info "Checking model: $model"

        # Check if model already exists
        if ollama list | grep -q "$model"; then
            print_success "$model already downloaded"
        else
            print_info "Pulling $model (this may take a while)..."
            ollama pull "$model"
            print_success "$model downloaded"
        fi
    done
}

# Install uv
install_uv() {
    print_header "Installing uv"

    if command -v uv &> /dev/null; then
        print_success "uv already installed"
        return
    fi

    print_info "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Add to PATH for this session
    export PATH="$HOME/.cargo/bin:$PATH"

    if command -v uv &> /dev/null; then
        print_success "uv installed successfully"
    else
        print_error "Failed to install uv"
        print_info "You may need to restart your shell or add ~/.cargo/bin to PATH"
        exit 1
    fi
}

# Setup Python virtual environment
setup_venv() {
    print_header "Setting Up Python Environment"

    if [ -d ".venv" ]; then
        print_warning "Virtual environment already exists"
        read -p "Do you want to recreate it? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            print_info "Removing old virtual environment..."
            rm -rf .venv
        else
            print_info "Using existing virtual environment"
            return
        fi
    fi

    print_info "Creating virtual environment..."
    uv venv
    print_success "Virtual environment created"

    print_info "Installing dependencies..."
    source .venv/bin/activate
    uv pip install -r requirements.txt
    print_success "Dependencies installed"
}

# Setup environment file
setup_env() {
    print_header "Configuring Environment"

    if [ -f ".env" ]; then
        print_warning ".env file already exists"
        read -p "Do you want to overwrite it? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_info "Keeping existing .env file"
            return
        fi
    fi

    if [ ! -f ".env.example" ]; then
        print_error ".env.example not found"
        exit 1
    fi

    print_info "Copying .env.example to .env..."
    cp .env.example .env
    print_success "Environment file created"
    print_warning "Edit .env to add your HF_TOKEN if wanted for faster dataset download"
}

# Download dataset
download_dataset() {
    print_header "Downloading Dataset"

    if [ -d "data/cnn_dailymail" ]; then
        print_warning "Dataset already exists at data/cnn_dailymail"
        read -p "Do you want to re-download it? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_info "Skipping dataset download"
            return
        fi
        print_info "Removing old dataset..."
        rm -rf data/cnn_dailymail
    fi

    print_info "Downloading CNN/DailyMail dataset (this may take a while)..."
    source .venv/bin/activate
    python data/getdata.py

    if [ -d "data/cnn_dailymail" ]; then
        print_success "Dataset downloaded successfully"
    else
        print_error "Dataset download failed"
        print_warning "You may need to add HF_TOKEN to .env and run: python data/getdata.py"
    fi
}

# Validate environment
validate_env() {
    print_header "Validating Environment"

    print_info "Running environment validation..."
    source .venv/bin/activate
    python start.py setup
}

# Main setup function
main() {
    print_header "Vestr RAG System - Automated Setup"

    echo "This script will:"
    echo "  1. Check Python version"
    echo "  2. Install Ollama (if needed)"
    echo "  3. Start Ollama server"
    echo "  4. Pull required models (llama3.2, nomic-embed-text)"
    echo "  5. Install uv (if needed)"
    echo "  6. Create virtual environment and install dependencies"
    echo "  7. Setup .env configuration"
    echo "  8. Download CNN/DailyMail dataset"
    echo "  9. Validate environment"
    echo
    read -p "Continue? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        print_info "Setup cancelled"
        exit 0
    fi

    # Run setup steps
    detect_os
    check_python
    install_ollama
    start_ollama
    pull_models
    install_uv
    setup_venv
    setup_env
    download_dataset
    validate_env

    print_header "Setup Complete! 🎉"
    echo
    print_success "Your Vestr RAG system is ready to use!"
    echo
    echo "Next steps:"
    echo "  1. Activate virtual environment: ${BLUE}source .venv/bin/activate${NC}"
    echo "  2. Index test data: ${BLUE}python start.py consume --test${NC}"
    echo "  3. Query the system: ${BLUE}python start.py generate --query \"your question\"${NC}"
    echo
    echo "For more information, see README.md"
    echo
}

# Run main function
main
