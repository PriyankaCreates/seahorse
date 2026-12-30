Seeds 0-4; differences are paired against the full model.

| Variant | One annotator (17% wrong) | Worst labels (40% wrong) |
|---|---:|---:|
| Full model (Seahorse + DER++) | 41.7 [39.3, 44.1] | 36.2 [34.2, 38.3] |
| without scheduled replay | 40.4 [37.9, 42.9], -1.3 (p=0.332) | 34.6 [30.0, 39.1], -1.7 (p=0.427) |
| without reinforcement | 38.0 [35.9, 40.1], -3.7 (p=0.032) | 29.9 [24.7, 35.1], -6.4 (p=0.025) |
| without controlled forgetting | 37.0 [34.0, 40.0], -4.7 (p=0.004) | 31.7 [28.8, 34.6], -4.6 (p=0.014) |
| forget weakest traces only | 41.4 [40.2, 42.5], -0.3 (p=0.767) | 35.4 [31.8, 39.0], -0.9 (p=0.469) |
| forget consolidated traces only | 31.3 [29.4, 33.3], -10.3 (p<0.001) | 25.6 [21.4, 29.8], -10.6 (p<0.001) |
| DER++ (no Seahorse memory) | 36.7 [29.0, 44.5], -4.9 (p=0.091) | 31.7 [26.8, 36.6], -4.6 (p=0.070) |
