#!/bin/bash

# Environment variable diagnostic script

echo "🔍 Environment Variable Diagnostic"
echo "================================="

echo ""
echo "1. Current working directory:"
pwd

echo ""
echo "2. Checking for .env file:"
if [ -f .env ]; then
    echo "✅ .env file found"
    echo "Contents:"
    cat .env
else
    echo "❌ .env file not found"
fi

echo ""
echo "3. Environment variables in current shell:"
echo "GOOGLE_CLOUD_PROJECT: ${GOOGLE_CLOUD_PROJECT:-'NOT SET'}"
echo "OPENAI_API_KEY: ${OPENAI_API_KEY:-'NOT SET'}"

echo ""
echo "4. Loading .env file and checking again:"
if [ -f .env ]; then
    source .env
    echo "After loading .env:"
    echo "GOOGLE_CLOUD_PROJECT: ${GOOGLE_CLOUD_PROJECT:-'NOT SET'}"
    echo "OPENAI_API_KEY: ${OPENAI_API_KEY:-'NOT SET'}"
else
    echo "❌ Cannot load .env file"
fi

echo ""
echo "5. Testing Python script:"
if [ -f src/app_comparison.py ]; then
    echo "✅ Python script found"
    python3 src/app_comparison.py --test-only
else
    echo "❌ Python script not found"
fi
