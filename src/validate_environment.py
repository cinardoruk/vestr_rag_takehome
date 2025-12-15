import sys
import subprocess
import src.config as config


def check_python_version():
    """Verify Python 3.10+"""
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ required")
        print(f"   Current: {sys.version}")
        return False
    print(f"✓ Python version OK: {sys.version_info.major}.{sys.version_info.minor}")
    return True


def check_ollama():
    """Verify Ollama is running"""
    import requests

    try:
        r = requests.get(config.OLLAMA_BASE_URL, timeout=2)
        print("✓ Ollama is running")
        return True
    except:
        print("❌ Ollama not running")
        print("   Start with: ollama serve")
        print("   Or install from: https://ollama.com")
        return False


def check_models():
    """Verify required Ollama models are installed"""
    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=5
        )
        models = result.stdout

        required = ["llama3.2", "nomic-embed-text"]
        missing = [m for m in required if m not in models]

        if not missing:
            print("✓ Required models installed")
            return True
        else:
            print(f"❌ Missing models: {', '.join(missing)}")
            print("   Install with:")
            for model in missing:
                print(f"   ollama pull {model}")
            return False
    except Exception as e:
        print(f"❌ Cannot check Ollama models: {e}")
        return False


def check_dependencies():
    """Verify Python packages are installed"""
    required_packages = [
        "langchain_ollama",
        "langchain_text_splitters",
        "chromadb",
        "datasets",
    ]

    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)

    if not missing:
        print("✓ All dependencies installed")
        return True
    else:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
        return False


def check_dataset():
    """Check if dataset is downloaded"""
    import os

    if os.path.exists("./data/cnn_dailymail"):
        print("✓ Dataset downloaded")
        return True
    else:
        print("⚠️  Dataset not found")
        print("   Run: python data/download_dataset.py")
        return False


def validate_environment():
    print("Validating RAG system setup...\n")

    checks = {
        "Python version": check_python_version(),
        "Ollama running": check_ollama(),
        "Ollama models": check_models(),
        "Dependencies": check_dependencies(),
        "Dataset": check_dataset(),
    }

    print("\n" + "=" * 50)
    if all(checks.values()):
        print("🎉 All checks passed! Ready to run the project.")
        print("   Consume: python start.py consume --test")
        print("   Generate: python start.py generate --query \"your question\"")
    else:
        print("⚠️  Please fix the issues above before running.")
        sys.exit(1)


if __name__ == "__main__":
    validate_environment()
