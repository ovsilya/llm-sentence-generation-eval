#!/bin/bash

# Simple script to run the model comparison with proper environment setup

# Parse command line arguments
SAMPLES=3
while [[ $# -gt 0 ]]; do
    case $1 in
        -n|--samples)
            SAMPLES="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [-n SAMPLES]"
            echo "  -n, --samples    Number of data samples to test (default: 3)"
            echo "  -h, --help       Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option $1"
            echo "Use -h or --help for usage information"
            exit 1
            ;;
    esac
done

echo "🚀 Starting Model Comparison ($SAMPLES samples)..."

# Check if .env file exists
if [ ! -f .env ]; then
    echo "❌ .env file not found. Please run ./scripts/setup_api_keys.sh first"
    exit 1
fi

# Run the comparison (Python script will auto-load .env)
echo "🎯 Starting model comparison..."
python3 src/app_comparison.py --samples $SAMPLES
