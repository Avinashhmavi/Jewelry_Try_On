#!/bin/bash

# Navigate to the script's directory
cd "$(dirname "$0")"

# Activate virtual environment
source .venv/bin/activate

# Run Streamlit app
streamlit run app.py

