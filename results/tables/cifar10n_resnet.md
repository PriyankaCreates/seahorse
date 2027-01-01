Reduced ResNet-18, final accuracy (%), mean [95% CI] over 5 seeds; memory shares are means over the same seeds.

| Labels | DER++ | Seahorse + DER++ | Difference |
|---|---:|---:|---:|
| clean | 47.2 [45.3, 49.2] | 42.7 [40.3, 45.1] | -4.5 (p=0.017, better on 0/5) |
| random1 | 34.5 [30.8, 38.3] | 32.7 [27.1, 38.3] | -1.9 (p=0.303, better on 2/5) |
| worse | 27.8 [26.9, 28.8] | 26.6 [20.6, 32.7] | -1.2 (p=0.639, better on 3/5) |

| Labels | Mislabelled in final memory, DER++ | Mislabelled in final memory, Seahorse + DER++ | Seahorse forgetting by failed recall | Mislabelled among those |
|---|---:|---:|---:|---:|
| random1 | 16.3% | 21.4% | 8% | 59% |
| worse | 40.3% | 44.8% | 12% | 77% |
