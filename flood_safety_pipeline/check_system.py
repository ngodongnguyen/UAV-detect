#!/usr/bin/env python3
"""
Test script to verify system setup
Run this to check if everything is working
"""

import sys
from pathlib import Path

def test_imports():
    """Test all required imports"""
    print("Testing imports...")
    
    tests = {
        "cv2": "OpenCV",
        "numpy": "NumPy", 
        "ultralytics": "Ultralytics YOLO",
        "openai": "OpenAI (optional)"
    }
    
    results = {}
    for module, name in tests.items():
        try:
            __import__(module)
            results[name] = "✅ OK"
        except ImportError:
            results[name] = "❌ Missing"
    
    for name, status in results.items():
        print(f"  {name}: {status}")
    
    return all("✅" in v for v in results.values() if "optional" not in v)


def test_modules():
    """Test project modules"""
    print("\nTesting project modules...")
    
    modules = [
        "config",
        "detector",
        "llm_client",
        "risk_logic"
    ]
    
    results = {}
    for module in modules:
        try:
            __import__(module)
            results[module] = "✅ OK"
        except Exception as e:
            results[module] = f"❌ Error: {e}"
    
    for module, status in results.items():
        print(f"  {module}.py: {status}")
    
    return all("✅" in v for v in results.values())


def test_directories():
    """Test required directories"""
    print("\nTesting directories...")
    
    dirs = ["logs", "alerts", "models", "utils", "tests"]
    
    results = {}
    for d in dirs:
        path = Path(d)
        if path.exists():
            results[d] = "✅ Exists"
        else:
            results[d] = "❌ Missing"
    
    for d, status in results.items():
        print(f"  {d}/: {status}")
    
    return all("✅" in v for v in results.values())


def test_files():
    """Test required files"""
    print("\nTesting files...")
    
    files = [
        "main.py",
        "config.py",
        "detector.py",
        "llm_client.py",
        "risk_logic.py",
        "requirements.txt",
        "README.md"
    ]
    
    results = {}
    for f in files:
        path = Path(f)
        if path.exists():
            results[f] = "✅ Exists"
        else:
            results[f] = "❌ Missing"
    
    for f, status in results.items():
        print(f"  {f}: {status}")
    
    return all("✅" in v for v in results.values())


def main():
    """Run all tests"""
    print("="*60)
    print("FLOOD SAFETY PIPELINE - SYSTEM CHECK")
    print("="*60 + "\n")
    
    tests = [
        ("Imports", test_imports),
        ("Modules", test_modules),
        ("Directories", test_directories),
        ("Files", test_files)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append(result)
        except Exception as e:
            print(f"\n❌ {name} test failed: {e}")
            results.append(False)
    
    print("\n" + "="*60)
    if all(results):
        print("✅ ALL TESTS PASSED! SYSTEM READY!")
        print("="*60)
        print("\nYou can now run:")
        print("  python main.py --mock-llm")
        return 0
    else:
        print("❌ SOME TESTS FAILED!")
        print("="*60)
        print("\nPlease fix the issues above and try again.")
        print("Run: pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())

