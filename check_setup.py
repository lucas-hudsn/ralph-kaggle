#!/usr/bin/env python3
"""
Setup and verification script for Ralph Kaggle Solver with Ollama
"""

import subprocess
import sys
from pathlib import Path


def check_ollama():
    """Check if Ollama is running and accessible."""
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            print("✓ Ollama is running on http://localhost:11434")
            return True
    except Exception as e:
        print(f"✗ Cannot connect to Ollama: {e}")
        print("  Make sure Ollama is installed and running:")
        print("  1. Download from https://ollama.ai")
        print("  2. Run: ollama serve")
        return False


def check_model():
    """Check if Qwen3-Coder:30b is installed."""
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            
            qwen_models = [m for m in model_names if "qwen3-coder" in m]
            if qwen_models:
                print(f"✓ Found Qwen model(s): {', '.join(qwen_models)}")
                return True
            else:
                print("✗ Qwen3-Coder:30b not found in Ollama")
                print("  Pull it with: ollama pull qwen3-coder:30b")
                print(f"  Available models: {', '.join(model_names) if model_names else 'None'}")
                return False
    except Exception as e:
        print(f"✗ Could not check Ollama models: {e}")
        return False


def check_python_deps():
    """Check Python dependencies."""
    required = {
        "langchain": "LangChain",
        "langchain_ollama": "LangChain-Ollama",
        "kaggle": "Kaggle API",
        "pandas": "Pandas",
        "typer": "Typer",
    }
    
    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"✓ {name} installed")
        except ImportError:
            print(f"✗ {name} not installed")
            missing.append(module)
    
    return len(missing) == 0


def check_kaggle_creds():
    """Check if Kaggle credentials are configured."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        print(f"✓ Kaggle credentials found at {kaggle_json}")
        return True
    else:
        print(f"✗ Kaggle credentials not found")
        print(f"  Download from: https://www.kaggle.com/settings/account")
        print(f"  Save to: {kaggle_json}")
        return False


def main():
    print("Ralph Kaggle Solver - Setup Verification\n")
    print("=" * 50)
    
    checks = [
        ("Ollama Running", check_ollama),
        ("Qwen Model Available", check_model),
        ("Python Dependencies", check_python_deps),
        ("Kaggle Credentials", check_kaggle_creds),
    ]
    
    results = []
    for name, check_fn in checks:
        print(f"\n{name}:")
        print("-" * 50)
        results.append(check_fn())
    
    print("\n" + "=" * 50)
    if all(results):
        print("✓ All checks passed! Ready to use Ralph Kaggle Solver")
        print("\nUsage examples:")
        print("  python main.py download house-prices-advanced-regression-techniques")
        print("  python main.py solve house-prices-advanced-regression-techniques")
        return 0
    else:
        print("✗ Some checks failed. See above for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
