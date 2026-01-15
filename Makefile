# Fun-ASR OpenAI Compatible API Makefile

# Load environment variables from .env file
ifneq (,$(wildcard .env))
    include .env
    export
endif

# Default values if not set in .env
MODEL_DIR ?= FunAudioLLM/Fun-ASR-Nano-2512
PORT ?= 8000
HOST ?= 0.0.0.0
DEVICE ?= cuda:0
IMAGE_NAME ?= funasr:openai-latest
GPU_IDS ?= all
VAD_MODEL ?=

.PHONY: help install run docker-build docker-up docker-down docker-logs test clean

help:
	@echo "Fun-ASR OpenAI Compatible API - Available Commands:"
	@echo ""
	@echo "  make install       - Install dependencies"
	@echo "  make run           - Run API server locally"
	@echo "  make docker-build  - Build Docker image"
	@echo "  make docker-up     - Start Docker container"
	@echo "  make docker-down   - Stop Docker container"
	@echo "  make docker-logs   - View Docker logs"
	@echo "  make test          - Run API tests"
	@echo "  make clean         - Clean up temporary files"
	@echo ""

install:
	pip install -r requirements.txt
	pip install fastapi uvicorn python-multipart openai

run:
	python3 runtime/python/fastapi/openai_compatible.py \
		--model_dir $(MODEL_DIR) \
		--port $(PORT) \
		--host $(HOST) \
		--device $(DEVICE) \
		$(if $(VAD_MODEL),--vad_model $(VAD_MODEL))

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-up:
	MODEL_DIR=$(MODEL_DIR) PORT=$(PORT) HOST=$(HOST) DEVICE=$(DEVICE) GPU_IDS=$(GPU_IDS) docker compose up -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

docker-restart:
	docker compose restart

test:
	@echo "Running API tests..."
	@if [ -f tests/test_openai_api.sh ]; then \
		chmod +x tests/test_openai_api.sh && \
		bash tests/test_openai_api.sh; \
	else \
		echo "Test script not found"; \
	fi

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
