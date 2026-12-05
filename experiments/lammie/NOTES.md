# STATUS: SUPERSEDED / INVALID CONFIG (2026-12-05)
These runs used aihwkit mapping.weight_scaling_omega = 0.0 (library default), which the dedicated drift thread
showed breaks ADC/GDC scaling; its corrected study (omega = 1.0) lives on branch claude/project-thread-acp9yd
(analog-irdrop-map PR #18) and in /mnt/project-files/veqic-report/drift-rank/. Do NOT cite the verdicts below.
Kept only as a record. Still-useful side observations: lm_head blow-up from the ln_f outlier channel under
per-token 8-bit DAC, and the FFN-tier probe (no tested IO/noise variant gives Corey's 12-14).

# Lammie drift-ranking replication: running notes

## GPT-2 (48 block projections, n=10 seeds, 16x1024 WikiText-103 test tokens; base PPL 30.81)
Pre-registered verdicts (PREREG.md):
- t=0 replication vs Fig. 3: top-1 MATCHES (h0.attn_out: 37.2 vs his 33.1); mid-block attn_out tolerant
  MATCHES (max 0.14 vs his <0.22); Q/K/V moderate ~0.6-1.8 (his ~1-3). FFN second tier NOT reproduced:
  h1/h2 ffn_up 0.88/1.00 (his 14.0/11.8), h0 ffn_down 0.45 (his 12.8); h11.attn_out 2.84 (his 7.3).
  Top-4 overlap 1/4 -> replication criterion FAILS on the second tier.
  Probe (2 seeds, 4k tokens): aihwkit default IO (7-bit in, out_noise 0.06), IBM PCMLike prog noise, or
  noise-only variants all keep FFN Delta < 1.5 while h0.attn_out stays 16-280. The stated protocol does not
  produce his FFN tier; his exact config is needed (question for him).
- 1 day: rho = 0.906, top-4 kept 3/4, threshold crossings 0 -> PRESERVED (just above the 0.90 bar).
- 1 month: rho = 0.846, top-4 kept 2/4 (lost 2 -> CHANGES rule), 2 projections cross Delta>3
  (h2.qkv 4.14, h0.qkv 3.45). Split-half t=0 reliability 0.983 (guard 0.933) -> change is beyond seed noise.
  Verdict: RANKING CHANGES at 1 month (by top-4 rule; rho in PARTIAL band).
- Drift amplifies h0.attn_out 37 -> 103 (1 day) -> 187 (1 month): Q/K/V of early blocks rise, h11.attn_out flat.
- lm_head: Delta ~1e5 at t=0 (final ln_f output has a ~290 outlier channel; per-token 8-bit DAC destroys
  the other channels). His 6.4 not reproducible with 8-bit input; lm_head run last, reported separately.
