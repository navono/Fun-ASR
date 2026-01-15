#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Fun-ASR OpenAI Compatible API using OpenAI Python SDK
"""

import os
from openai import OpenAI

# Initialize OpenAI client pointing to Fun-ASR API
client = OpenAI(
    api_key="sk-dummy-key",  # Fun-ASR doesn't require API key
    base_url="http://localhost:8000/v1"
)


def test_basic_transcription(audio_file: str):
    """Test basic transcription"""
    print("=" * 60)
    print("Test 1: Basic Transcription")
    print("=" * 60)
    
    with open(audio_file, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="fun-asr-nano",
            file=f
        )
    
    print(f"Transcription: {transcript.text}")
    print()


def test_transcription_with_language(audio_file: str):
    """Test transcription with language specified"""
    print("=" * 60)
    print("Test 2: Transcription with Language")
    print("=" * 60)
    
    with open(audio_file, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="fun-asr-nano",
            file=f,
            language="zh"
        )
    
    print(f"Transcription (Chinese): {transcript.text}")
    print()


def test_transcription_with_prompt(audio_file: str):
    """Test transcription with hotwords prompt"""
    print("=" * 60)
    print("Test 3: Transcription with Hotwords")
    print("=" * 60)
    
    with open(audio_file, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="fun-asr-nano",
            file=f,
            prompt="阿里巴巴,通义实验室,语音识别"
        )
    
    print(f"Transcription with hotwords: {transcript.text}")
    print()


def test_verbose_json_response(audio_file: str):
    """Test verbose JSON response"""
    print("=" * 60)
    print("Test 4: Verbose JSON Response")
    print("=" * 60)
    
    with open(audio_file, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="fun-asr-nano",
            file=f,
            response_format="verbose_json"
        )
    
    print(f"Task: {transcript.task}")
    print(f"Language: {transcript.language}")
    print(f"Text: {transcript.text}")
    print()


def test_text_response(audio_file: str):
    """Test text response format"""
    print("=" * 60)
    print("Test 5: Text Response Format")
    print("=" * 60)
    
    with open(audio_file, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="fun-asr-nano",
            file=f,
            response_format="text"
        )
    
    print(f"Text response: {transcript}")
    print()


def main():
    """Run all tests"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python test_openai_sdk.py <audio_file>")
        print("Example: python test_openai_sdk.py test_audio.mp3")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    
    if not os.path.exists(audio_file):
        print(f"Error: Audio file not found: {audio_file}")
        sys.exit(1)
    
    print("=" * 60)
    print("Fun-ASR OpenAI SDK Test Suite")
    print("=" * 60)
    print()
    
    try:
        test_basic_transcription(audio_file)
        test_transcription_with_language(audio_file)
        test_transcription_with_prompt(audio_file)
        test_verbose_json_response(audio_file)
        test_text_response(audio_file)
        
        print("=" * 60)
        print("All tests completed successfully!")
        print("=" * 60)
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
