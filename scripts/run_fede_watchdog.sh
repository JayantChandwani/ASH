#!/bin/bash
# Watchdog for the long FedE run: keeps ollama up, resumes the script on crash.
cd /home/users/Jayant/ASH
LOG=outputs/fede_100.log
export ASH_LLM_CONFIG=ash/configs/llm/ollama.json   # pin this arm to ollama
for attempt in $(seq 1 30); do
  if ! curl -s -m 5 http://localhost:11434/api/version >/dev/null; then
    echo "[$(date)] starting ollama daemon" >> "$LOG"
    OLLAMA_MODELS=$HOME/.ollama/models OLLAMA_KEEP_ALIVE=-1 \
      CUDA_VISIBLE_DEVICES=1 nohup ~/.local/bin/ollama serve \
      >> ~/opt/downloads/ollama-serve.log 2>&1 &
    sleep 6
  fi
  .venv/bin/python scripts/render_benchmark_fede.py --resume >> "$LOG" 2>&1
  if grep -q "^done$" "$LOG" 2>/dev/null && [ "$(pgrep -f 'render_benchmark_fede' | wc -l)" -le 1 ]; then
    break
  fi
  echo "[$(date)] attempt $attempt crashed; retrying in 15s" >> "$LOG"
  sleep 15
done
echo "[$(date)] watchdog finished" >> "$LOG"
