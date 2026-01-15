#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenAI-compatible Audio Transcription API for Fun-ASR
Implements /v1/audio/transcriptions endpoint compatible with OpenAI's Whisper API
"""

import os
import sys
import argparse
import logging
import tempfile
from typing import Optional, Literal
from pathlib import Path

from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import torch

# Add parent directory to path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/../../..'.format(ROOT_DIR))

from funasr import AutoModel

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)

# Global model instance
asr_model: Optional[AutoModel] = None

# Supported audio formats
SUPPORTED_FORMATS = {'.mp3', '.mp4', '.mpeg', '.mpga', '.m4a', '.wav', '.webm', '.flac', '.ogg'}

# Language mapping
LANGUAGE_MAP = {
    'zh': '中文',
    'en': '英文',
    'ja': '日文',
    'yue': '粤语',
    'ko': '韩文',
    'vi': '越南语',
    'id': '印尼语',
    'th': '泰语',
    'ms': '马来语',
    'fil': '菲律宾语',
    'ar': '阿拉伯语',
    'hi': '印地语',
    'bg': '保加利亚语',
    'hr': '克罗地亚语',
    'cs': '捷克语',
    'da': '丹麦语',
    'nl': '荷兰语',
    'et': '爱沙尼亚语',
    'fi': '芬兰语',
    'el': '希腊语',
    'hu': '匈牙利语',
    'ga': '爱尔兰语',
    'lv': '拉脱维亚语',
    'lt': '立陶宛语',
    'mt': '马耳他语',
    'pl': '波兰语',
    'pt': '葡萄牙语',
    'ro': '罗马尼亚语',
    'sk': '斯洛伐克语',
    'sl': '斯洛文尼亚语',
    'sv': '瑞典语',
}

app = FastAPI(
    title="Fun-ASR OpenAI Compatible API",
    description="OpenAI-compatible Audio Transcription API for Fun-ASR",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranscriptionResponse(BaseModel):
    """Response model for transcription"""
    text: str


class VerboseTranscriptionResponse(BaseModel):
    """Verbose response model with additional metadata"""
    task: str = "transcribe"
    language: str
    duration: Optional[float] = None
    text: str


def load_model(model_dir: str, device: str = "cuda:0", vad_model: Optional[str] = None):
    """Load Fun-ASR model"""
    global asr_model
    
    logging.info(f"Loading model from: {model_dir}")
    logging.info(f"Using device: {device}")
    
    try:
        # Determine device
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                logging.warning("CUDA not available, falling back to CPU")
                device = "cpu"
        
        # Load model
        kwargs = {
            "model": model_dir,
            "trust_remote_code": True,
            "remote_code": "./model.py",
            "device": device,
            "hub": "ms"  # ModelScope
        }
        
        # Add VAD if specified
        if vad_model:
            kwargs["vad_model"] = vad_model
            kwargs["vad_kwargs"] = {"max_single_segment_time": 30000}
        
        asr_model = AutoModel(**kwargs)
        
        logging.info("Model loaded successfully")
        logging.info(f"Model path: {asr_model.model_path}")
        
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        raise


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    model_dir = os.getenv("MODEL_DIR", "FunAudioLLM/Fun-ASR-Nano-2512")
    device = os.getenv("DEVICE", "cuda:0")
    vad_model = os.getenv("VAD_MODEL", None)
    
    load_model(model_dir, device, vad_model)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": asr_model is not None
    }


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI compatible)"""
    return {
        "object": "list",
        "data": [
            {
                "id": "fun-asr-nano",
                "object": "model",
                "created": 1735689600,
                "owned_by": "funaudiollm"
            }
        ]
    }


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    file: UploadFile = File(..., description="The audio file to transcribe"),
    model: str = Form("fun-asr-nano", description="Model to use for transcription"),
    language: Optional[str] = Form(None, description="Language code (e.g., 'zh', 'en', 'ja')"),
    prompt: Optional[str] = Form(None, description="Optional text to guide the model's style"),
    response_format: Literal["json", "text", "verbose_json"] = Form("json", description="Response format"),
    temperature: float = Form(0.0, description="Sampling temperature (not used in Fun-ASR)"),
    timestamp_granularities: Optional[list[str]] = Form(None, description="Timestamp granularities (not yet supported)")
):
    """
    Transcribe audio to text (OpenAI compatible endpoint)
    
    Compatible with OpenAI's /v1/audio/transcriptions API
    
    Args:
        file: Audio file to transcribe
        model: Model ID (currently only supports fun-asr-nano)
        language: Language code (zh, en, ja, etc.)
        prompt: Optional hotwords/prompt text
        response_format: Output format (json, text, or verbose_json)
        temperature: Not used in Fun-ASR
        timestamp_granularities: Not yet supported
    
    Returns:
        Transcription result in requested format
    """
    global asr_model
    
    if asr_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file format
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {file_ext}. Supported formats: {', '.join(SUPPORTED_FORMATS)}"
        )
    
    # Save uploaded file to temporary location
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        # Map language code to Fun-ASR language name
        lang = None
        if language:
            lang = LANGUAGE_MAP.get(language.lower(), language)
        
        # Prepare generation parameters
        gen_kwargs = {
            "input": [tmp_file_path],
            "cache": {},
            "batch_size": 1,
        }
        
        # Add language if specified
        if lang:
            gen_kwargs["language"] = lang
        
        # Add hotwords if prompt is provided
        if prompt:
            # Split prompt into hotwords
            hotwords = [w.strip() for w in prompt.split(',') if w.strip()]
            if hotwords:
                gen_kwargs["hotwords"] = hotwords
        
        # Add ITN (Inverse Text Normalization)
        gen_kwargs["itn"] = True
        
        # Generate transcription
        logging.info(f"Transcribing file: {file.filename}")
        logging.info(f"Parameters: language={lang}, hotwords={gen_kwargs.get('hotwords', [])}")
        
        result = asr_model.generate(**gen_kwargs)
        
        # Extract text
        text = result[0]["text"] if result and len(result) > 0 else ""
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        
        # Format response based on requested format
        if response_format == "text":
            return text
        elif response_format == "verbose_json":
            return VerboseTranscriptionResponse(
                task="transcribe",
                language=lang or "auto",
                text=text
            )
        else:  # json
            return TranscriptionResponse(text=text)
    
    except Exception as e:
        logging.error(f"Transcription failed: {e}")
        # Clean up temporary file if it exists
        if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@app.post("/v1/audio/translations")
async def create_translation(
    file: UploadFile = File(...),
    model: str = Form("fun-asr-nano"),
    prompt: Optional[str] = Form(None),
    response_format: Literal["json", "text", "verbose_json"] = Form("json"),
    temperature: float = Form(0.0)
):
    """
    Translate audio to English (OpenAI compatible endpoint)
    
    Note: Fun-ASR doesn't support translation, this endpoint returns transcription instead
    """
    raise HTTPException(
        status_code=501,
        detail="Translation not supported. Fun-ASR only supports transcription. Use /v1/audio/transcriptions instead."
    )


def main():
    parser = argparse.ArgumentParser(description="Fun-ASR OpenAI Compatible API Server")
    parser.add_argument("--model_dir", type=str, default="FunAudioLLM/Fun-ASR-Nano-2512",
                        help="Model directory or ModelScope model ID")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use (cuda:0, cpu, etc.)")
    parser.add_argument("--vad_model", type=str, default=None,
                        help="VAD model to use (e.g., fsmn-vad)")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to run the server on")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Host to bind the server to")
    
    args = parser.parse_args()
    
    # Set environment variables for startup event
    os.environ["MODEL_DIR"] = args.model_dir
    os.environ["DEVICE"] = args.device
    if args.vad_model:
        os.environ["VAD_MODEL"] = args.vad_model
    
    # Run server
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
