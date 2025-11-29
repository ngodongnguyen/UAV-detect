#!/usr/bin/env python3
"""
Setup script for Flood Safety Monitoring System
Hackathon Quick Setup
"""

import os
import sys
import subprocess


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(text.center(60))
    print("="*60 + "\n")


def check_python_version():
    """Check Python version"""
    print("Checking Python version...")
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python {sys.version.split()[0]} detected")
    return True


def install_requirements():
    """Install required packages"""
    print("\nInstalling requirements...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install requirements")
        return False


def check_api_key():
    """Check if OpenAI API key is set"""
    print("\nChecking API key...")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("⚠️  OpenAI API key not set!")
        print("   Please set OPENAI_API_KEY environment variable:")
        print("   - Windows: set OPENAI_API_KEY=your_key_here")
        print("   - Linux/Mac: export OPENAI_API_KEY=your_key_here")
        print("\n   Or use --mock-llm flag for testing without API")
        return False
    print("✅ API key is set")
    return True


def create_directories():
    """Create necessary directories"""
    print("\nCreating directories...")
    dirs = ["logs", "alerts", "models"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✅ Directories created")


def download_yolo_model():
    """Download YOLO model"""
    print("\nDownloading YOLO model...")
    print("(This will happen automatically on first run)")
    print("✅ YOLO setup ready")


def run_test():
    """Run quick test"""
    print("\nRunning quick test...")
    try:
        # Test imports
        import cv2
        import numpy as np
        from ultralytics import YOLO
        print("✅ All packages imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False


def main():
    """Main setup function"""
    print_header("FLOOD SAFETY MONITORING SYSTEM")
    print_header("SETUP SCRIPT / SCRIPT CÀI ĐẶT")
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Create directories
    create_directories()
    
    # Download YOLO model
    download_yolo_model()
    
    # Run test
    if not run_test():
        return False
    
    # Check API key (warning only)
    has_api_key = check_api_key()
    
    # Success message
    print_header("SETUP COMPLETE! / HOÀN TẤT CÀI ĐẶT!")
    
    print("\n📋 Next steps / Bước tiếp theo:\n")
    
    if not has_api_key:
        print("1. Set your OpenAI API key:")
        print("   export OPENAI_API_KEY=your_key_here\n")
        print("   OR use mock LLM for testing:")
        print("   python main.py --mock-llm\n")
    
    print("2. Run the system:")
    print("   python main.py --source 0  # Webcam")
    print("   python main.py --source video.mp4  # Video file")
    print("   python main.py --mock-llm  # Test mode\n")
    
    print("3. Read the documentation:")
    print("   - README.md: Full documentation")
    print("   - EXAMPLES.md: Usage examples\n")
    
    print("Good luck with your hackathon! 🚀")
    print("Chúc may mắn với hackathon! 🚀\n")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

