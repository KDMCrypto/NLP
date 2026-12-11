#!/usr/bin/env bash

MODEL="${1:-Qwen/Qwen3-8B-FP8}"
BASE="${2:-http://localhost:8000/v1}"

curl -s "$BASE/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d @- <<EOF | python3 -m json.tool
{
  "model": "$MODEL",
  "messages": [{"role": "user", "content": "Write a funny story about stupid language models"}],
  "max_tokens": 200,
  "chat_template_kwargs": {"enable_thinking": false}
}
EOF
