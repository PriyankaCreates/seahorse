Final accuracy (%), mean of 5 seeds; recurring streams scored on the full 10-class test set.

| Stream | Fine-tuning | ER (reservoir) | ER (balanced) | DER++ | Seahorse | Seahorse + DER++ | Seahorse+DER++ minus DER++ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fashion, similar classes confused (30%) | 19.9 | 64.4 | 64.2 | 68.1 | 68.6 | 68.5 | +0.4 (p=0.936) |
| Fashion, similar classes confused (45%) | 19.9 | 60.5 | 61.8 | 62.6 | 63.5 | 61.0 | -1.6 (p=0.530) |
| MNIST, similar digits confused (30%) | 19.5 | 72.7 | 71.7 | 73.9 | 74.5 | 79.8 | +5.9 (p<0.001) |
| MNIST, 20 tasks, classes recur (clean) | 23.9 | 90.6 | 89.8 | 92.0 | 90.7 | 92.2 | +0.2 (p=0.630) |
| MNIST, 20 tasks, classes recur (30% noise) | 15.2 | 72.2 | 73.4 | 77.8 | 83.2 | 89.1 | +11.3 (p<0.001) |
| Fashion, 20 tasks, classes recur (clean) | 23.4 | 76.4 | 77.5 | 78.7 | 77.3 | 78.2 | -0.4 (p=0.749) |
| Fashion, 20 tasks, classes recur (30% noise) | 19.7 | 65.5 | 67.3 | 70.6 | 73.5 | 77.8 | +7.3 (p=0.018) |
