| Labels (share wrong) | Fine-tuning | ER (reservoir) | DER++ | Seahorse | Seahorse + DER++ | Joint (upper bound) |
|---|---:|---:|---:|---:|---:|---:|
| Original labels (0%) | 14.4 [12.0, 16.8] | 34.2 [27.6, 40.8] | 44.4 [42.7, 46.0] | 41.3 [28.6, 54.0] | 44.6 [42.3, 47.0] | 49.4 [45.0, 53.8] |
| Aggregate (3 annotators) (9%) | 15.5 [14.4, 16.6] | 35.9 [27.4, 44.3] | 40.3 [37.2, 43.5] | 37.9 [30.8, 44.9] | 42.6 [40.0, 45.2] | 49.3 [43.8, 54.7] |
| One annotator (17%) | 13.1 [6.2, 20.0] | 31.3 [23.7, 38.9] | 37.5 [33.7, 41.2] | 33.6 [32.0, 35.3] | 41.2 [39.8, 42.5] | 47.1 [44.4, 49.8] |
| Worst of 3 annotators (40%) | 10.8 [7.2, 14.4] | 29.0 [11.7, 46.4] | 31.4 [29.3, 33.4] | 29.3 [21.0, 37.7] | 35.1 [32.6, 37.7] | 42.6 [34.3, 50.8] |

| Labels | Seahorse + DER++ minus DER++ (pts) | Seahorse minus ER (pts) |
|---|---:|---:|
| Original labels (0%) | +0.2 (p=0.848, better on 7/10 seeds) | +7.1 (p=0.047) |
| Aggregate (3 annotators) (9%) | +2.3 (p=0.099, better on 7/10 seeds) | +2.0 (p=0.316) |
| One annotator (17%) | +3.7 (p=0.048, better on 7/10 seeds) | +2.4 (p=0.384) |
| Worst of 3 annotators (40%) | +3.7 (p=0.012, better on 8/10 seeds) | +0.3 (p=0.943) |
