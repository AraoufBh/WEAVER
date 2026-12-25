#!/bin/bash
# Fetches the annotated logs from their original providers, at pinned commits. Usage: scripts/get_data.sh <data folder>
set -e; D=${1:?data folder}; mkdir -p "$D"; H="$(cd "$(dirname "$0")" && pwd)"
clone() { [ -d "$D/$1" ] || git clone -q "$2" "$D/$1"; git -C "$D/$1" checkout -q "$3"; echo "$1 $3"; }
clone Agents_Failure_Attribution https://github.com/ag2ai/Agents_Failure_Attribution 1bcbbd96ba563400cededae6189833b8ea59dcae
clone trail-benchmark https://github.com/patronus-ai/trail-benchmark 0ffbed9db859b4a66250dc783fa4dccf86869595
clone AgentRx https://github.com/microsoft/AgentRx 7a18c79708e7671be15124460f4f7296107c2a55
clone StepFinder https://github.com/taiyu-zhu/StepFinder 48d71c7090adca3667a31b043a78484f407b4a2f
python "$H/download_longrca.py" "$D"
python -c "import tiktoken; tiktoken.get_encoding('o200k_base'); print('token vocabulary ready')" || echo "The token vocabulary could not be downloaded. The wheel of litellm contains it: copy the files with 40-character names from litellm/litellm_core_utils/tokenizers to a folder and set TIKTOKEN_CACHE_DIR to it."
