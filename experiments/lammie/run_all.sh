#!/bin/bash
# Resumable chain: GPT-2 blocks (n=10, 16k tok) -> Qwen2.5-0.5B blocks (n=5, 8k tok) -> GPT-2 lm_head (slow)
cd "$(dirname "$0")"
P=/home/user/data_wt103/test.parquet
SKIP=lm_head OUT=res_gpt2.jsonl MODEL=gpt2 NWIN=16 SEEDS=10 python3 sens.py $P >> log_gpt2.txt 2>&1
SKIP=lm_head OUT=res_qwen.jsonl MODEL=qwen NWIN=8 SEEDS=5 python3 sens.py $P >> log_qwen.txt 2>&1
ONLY=lm_head OUT=res_gpt2.jsonl MODEL=gpt2 NWIN=16 SEEDS=10 python3 sens.py $P >> log_gpt2.txt 2>&1
