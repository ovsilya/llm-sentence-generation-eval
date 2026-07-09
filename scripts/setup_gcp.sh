#!/bin/bash

# LLM Sentence Generation - GCP Setup Script

echo "🚀 Setting up GCP environment for LLM Sentence Generation"

# Check if gcloud is installed
if ! command -v gcloud &> /dev/null; then
    echo "❌ gcloud CLI not found. Please install it first:"
    echo "   https://cloud.google.com/sdk/docs/install"
    exit 1
fi

# Check if user is authenticated
if ! gcloud auth list --filter=status:ACTIVE --format="value(account)" | grep -q .; then
    echo "🔐 Please authenticate with GCP:"
    gcloud auth login
fi

# Get current project
CURRENT_PROJECT=$(gcloud config get-value project)
echo "📋 Current GCP Project: $CURRENT_PROJECT"

# Set environment variable
export GOOGLE_CLOUD_PROJECT=$CURRENT_PROJECT
echo "✅ GOOGLE_CLOUD_PROJECT set to: $CURRENT_PROJECT"

# Enable required APIs
echo "🔧 Enabling required APIs..."
gcloud services enable aiplatform.googleapis.com
gcloud services enable generativelanguage.googleapis.com

# Install Python dependencies
echo "📦 Installing Python dependencies..."
pip install -r requirements.txt

echo "✅ Setup complete!"
echo ""
echo "To run the comparison:"
echo "  python src/app_comparison.py --samples 5"
echo ""
echo "Make sure your GCP project has Vertex AI enabled and you have the necessary permissions."
