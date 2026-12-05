#!/bin/bash
# Dev split: tune ONLY on GPT-2 h0.attn.c_attn (ONLY=0); then freeze configs for all other layers.
cd "$(dirname "$0")"
for ds in 0.01 0.04; do MODES=std DS=$ds ONLY=0 python3 -I llm_h1h2.py gpt2 dev_std_d$ds.jsonl > /dev/null 2>&1; done
for cfg in "0.2 0.01" "0.2 0.04" "0.5 0.04" "1.0 0.04" "0.2 0.08"; do set -- $cfg
  MODES=act PC=$1 DA=$2 ONLY=0 python3 -I llm_h1h2.py gpt2 dev_act_pc$1_d$2.jsonl > /dev/null 2>&1; done
