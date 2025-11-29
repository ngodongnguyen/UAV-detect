#!/bin/bash
# Flood Safety Pipeline - Linux/Mac Demo Script
# =============================================

echo ""
echo "========================================="
echo "  FLOOD SAFETY PIPELINE DEMO"
echo "========================================="
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 not found. Please install Python 3.8+"
    exit 1
fi

# Check if in correct directory
if [ ! -f "main.py" ]; then
    echo "ERROR: Please run this script from the flood_safety_pipeline directory"
    exit 1
fi

# Install dependencies if needed
echo "Checking dependencies..."
if ! python3 -c "import ultralytics" 2>/dev/null; then
    echo "Installing dependencies..."
    pip3 install -r requirements.txt
fi

echo ""
echo "Select demo mode:"
echo "  1. Webcam (live camera)"
echo "  2. Video file"
echo "  3. Mock mode (no API key needed)"
echo "  4. Interactive demo"
echo "  5. Exit"
echo ""

read -p "Enter choice (1-5): " choice

case $choice in
    1)
        echo "Starting webcam demo..."
        python3 main.py --source 0
        ;;
    2)
        read -p "Enter video path: " video
        python3 main.py --source "$video"
        ;;
    3)
        echo "Starting mock demo with webcam..."
        python3 main.py --source 0 --mock
        ;;
    4)
        python3 demo.py --interactive
        ;;
    5)
        echo "Goodbye!"
        exit 0
        ;;
    *)
        echo "Invalid choice"
        ;;
esac

