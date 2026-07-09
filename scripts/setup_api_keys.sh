#!/bin/bash

# Setup script for API keys configuration

echo "🔧 Setting up API keys for Model Comparison"

# Check if .env file exists, if not create it
if [ ! -f .env ]; then
    echo "Creating .env file..."
    touch .env
fi

# Function to set environment variable
set_env_var() {
    local var_name=$1
    local var_description=$2
    
    echo ""
    echo "Please provide your $var_description:"
    echo "You can get it from: $3"
    read -p "Enter your $var_name: " api_key
    
    if [ ! -z "$api_key" ]; then
        # Remove existing line if it exists
        sed -i.bak "/^$var_name=/d" .env
        # Add new line
        echo "$var_name=$api_key" >> .env
        echo "✅ $var_name has been set"
    else
        echo "❌ $var_name was not provided"
    fi
}

# Set Google Cloud Project ID
echo ""
echo "Please provide your Google Cloud Project ID:"
read -p "Enter your GOOGLE_CLOUD_PROJECT: " project_id

if [ ! -z "$project_id" ]; then
    sed -i.bak "/^GOOGLE_CLOUD_PROJECT=/d" .env
    echo "GOOGLE_CLOUD_PROJECT=$project_id" >> .env
    echo "✅ GOOGLE_CLOUD_PROJECT has been set"
else
    echo "❌ GOOGLE_CLOUD_PROJECT was not provided"
fi

# Set OpenAI API Key
set_env_var "OPENAI_API_KEY" "OpenAI API Key" "https://platform.openai.com/api-keys"

echo ""
echo "🔧 Setup complete!"
echo ""
echo "📋 Your API keys have been saved to .env file"
echo ""
echo "⚠️  IMPORTANT: Environment variables are saved but not automatically loaded."
echo "   You need to load them in each new terminal session."
echo ""
echo "To run the comparison, use one of these methods:"
echo ""
echo "Method 1 - Use the convenience script (RECOMMENDED):"
echo "  ./scripts/run_comparison.sh"
echo ""
echo "Method 2 - Load from .env file:"
echo "  source .env"
echo "  python3 src/app_comparison.py"
echo ""
echo "Method 3 - One-liner:"
echo "  source .env && python3 src/app_comparison.py"
