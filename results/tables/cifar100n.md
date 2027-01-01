| Labels | Seahorse + DER++ | DER++ | Seahorse | ER (reservoir) | Fine-tuning | Joint (upper bound) |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100N human labels | 10.5 [8.7, 12.3] | 10.3 [8.9, 11.7] | 7.8 [4.2, 11.5] | 8.4 [6.1, 10.6] | 1.6 [0.8, 2.3] | 10.2 [8.5, 12.0] |
| Original labels | 13.0 [11.5, 14.4] | 12.2 [10.3, 14.1] | 10.8 [8.5, 13.2] | 9.9 [8.6, 11.2] | 1.3 [0.5, 2.0] | 11.7 [10.2, 13.2] |

| Labels | Seahorse + DER++ minus DER++ | Seahorse minus ER |
|---|---:|---:|
| noisy | +0.2 (p=0.310, better on 3/5 seeds) | -0.5 (p=0.565) |
| clean | +0.8 (p=0.228, better on 4/5 seeds) | +0.9 (p=0.270) |
