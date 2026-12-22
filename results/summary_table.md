| Method | best F1* (frac, PC, PQ) | max PC | min frac with PC>=0.95 | F1 / F1 1-to-1 there | 
|---|---|---|---|---|
| MSMP+ (baseline, no rules) | 0.035 (0.0001, 0.03, 0.06) | 1.000 | 0.6883 (r=2) | 0.779 / 0.799 (±0.037) |
| MSMP+ (baseline) + rules | 0.160 (0.0006, 0.20, 0.15) | 0.979 | 0.0572 (r=2) | 0.779 / 0.799 (±0.037) |
| Title words + rules | 0.155 (0.0003, 0.14, 0.19) | 0.979 | 0.0806 (r=2) | 0.780 / 0.799 (±0.037) |
| Rare tokens + rules | 0.312 (0.0004, 0.38, 0.27) | 0.887 | never | - |
| Model-code 3-shingles (map A) + rules | 0.736 (0.0002, 0.67, 0.82) | 0.699 | never | - |
| Hybrid (map A + map B as fallback) + rules | 0.459 (0.0009, 0.90, 0.31) | 0.979 | 0.0016 (r=10) | 0.784 / 0.801 (±0.036) |
| Hybrid, no rules | 0.344 (0.0013, 0.92, 0.21) | 1.000 | 0.0021 (r=12) | 0.787 / 0.804 (±0.035) |
| Hybrid, map B for all pairs (no fallback) + rules | 0.196 (0.0026, 0.93, 0.11) | 0.979 | 0.0035 (r=13) | 0.783 / 0.798 (±0.037) |
| No LSH (all rule-passing pairs) | 0.007 (0.0877, 0.98, 0.00) | 0.979 | 0.0877 (r=0) | 0.780 / 0.799 (±0.037) |
