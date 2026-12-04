#!/bin/bash
# Resumable chain: GPT-2 (n=10, 16k tokens) then Qwen2.5-0.5B (n=5, 8k tokens)
cd "$(dirname "$0")"
OUT=res_gpt2.jsonl MODEL=gpt2 NWIN=16 SEEDS=10 python3 sens.py /home/user/data_wt103/test.parquet >> log_gpt2.txt 2>&1
OUT=res_qwen.jsonl MODEL=qwen NWIN=8 SEEDS=5 python3 sens.py /home/user/data_wt103/test.parquet >> log_qwen.txt 2>&1
