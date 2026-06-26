#!/bin/bash
# Example configuration script for VQA Generation Pipeline

# Set your API key
export API_KEY="Your_Api_Key"

# Set the configured VLM model before running
: "${VLM_MODEL:?Set VLM_MODEL to your configured VLM model}"

# Set dataset paths
export DATASET_PATH=".../AriaEveryday_activaties"
export JSON_PATH=".../AriaEveryday_activaties/AriaEverydayActivities_download_urls.json"
export DATASET_NAME="AriaEveryday_Activities"

# Run full pipeline (verbose logging)
#python main.py \
#    --api-key "$API_KEY" \
#    --vlm-model "$VLM_MODEL" \
#    --dataset-path "$DATASET_PATH" \
#    --json-path "$JSON_PATH" \
#    --dataset-name "$DATASET_NAME" \
#    --limit 1:2 \
#    --question-factor 4 \
#    --sampling-density 60 \
#    --n-llms 20 \
#    --qa-n-llms 60 \
#    --temp-dir "tmp" \
#    --verbose

# Run test pipeline (simple logging - default)
python main.py \
    --api-key "$API_KEY" \
    --vlm-model "$VLM_MODEL" \
    --dataset-path "$DATASET_PATH" \
    --json-path "$JSON_PATH" \
    --dataset-name "$DATASET_NAME" \
    --limit 1:2 \
    --question-factor 1 \
    --sampling-density 5 \
    --n-llms 20 \
    --qa-n-llms 1 \
    --temp-dir "tmp" \
    --verbose
