#!/bin/bash
# Test script for Fun-ASR OpenAI Compatible API

BASE_URL="http://localhost:8000"
AUDIO_FILE="${1:-test_audio.mp3}"

echo "=========================================="
echo "Fun-ASR OpenAI API Test Suite"
echo "=========================================="
echo ""

# Test 1: Health check
echo "Test 1: Health Check"
echo "----------------------------------------"
curl -s "${BASE_URL}/health" | python3 -m json.tool
echo ""
echo ""

# Test 2: List models
echo "Test 2: List Models"
echo "----------------------------------------"
curl -s "${BASE_URL}/v1/models" | python3 -m json.tool
echo ""
echo ""

# Test 3: Basic transcription (JSON format)
echo "Test 3: Basic Transcription (JSON)"
echo "----------------------------------------"
if [ -f "$AUDIO_FILE" ]; then
    curl -s -X POST "${BASE_URL}/v1/audio/transcriptions" \
        -F "file=@${AUDIO_FILE}" \
        -F "model=fun-asr-nano" \
        | python3 -m json.tool
else
    echo "Audio file not found: $AUDIO_FILE"
    echo "Please provide an audio file as the first argument"
fi
echo ""
echo ""

# Test 4: Transcription with language specified
echo "Test 4: Transcription with Language (Chinese)"
echo "----------------------------------------"
if [ -f "$AUDIO_FILE" ]; then
    curl -s -X POST "${BASE_URL}/v1/audio/transcriptions" \
        -F "file=@${AUDIO_FILE}" \
        -F "model=fun-asr-nano" \
        -F "language=zh" \
        | python3 -m json.tool
else
    echo "Audio file not found: $AUDIO_FILE"
fi
echo ""
echo ""

# Test 5: Transcription with hotwords (prompt)
echo "Test 5: Transcription with Hotwords"
echo "----------------------------------------"
if [ -f "$AUDIO_FILE" ]; then
    curl -s -X POST "${BASE_URL}/v1/audio/transcriptions" \
        -F "file=@${AUDIO_FILE}" \
        -F "model=fun-asr-nano" \
        -F "prompt=阿里巴巴,通义实验室,语音识别" \
        | python3 -m json.tool
else
    echo "Audio file not found: $AUDIO_FILE"
fi
echo ""
echo ""

# Test 6: Verbose JSON response
echo "Test 6: Verbose JSON Response"
echo "----------------------------------------"
if [ -f "$AUDIO_FILE" ]; then
    curl -s -X POST "${BASE_URL}/v1/audio/transcriptions" \
        -F "file=@${AUDIO_FILE}" \
        -F "model=fun-asr-nano" \
        -F "response_format=verbose_json" \
        | python3 -m json.tool
else
    echo "Audio file not found: $AUDIO_FILE"
fi
echo ""
echo ""

# Test 7: Text response format
echo "Test 7: Text Response Format"
echo "----------------------------------------"
if [ -f "$AUDIO_FILE" ]; then
    curl -s -X POST "${BASE_URL}/v1/audio/transcriptions" \
        -F "file=@${AUDIO_FILE}" \
        -F "model=fun-asr-nano" \
        -F "response_format=text"
else
    echo "Audio file not found: $AUDIO_FILE"
fi
echo ""
echo ""

echo "=========================================="
echo "Test Suite Complete"
echo "=========================================="
