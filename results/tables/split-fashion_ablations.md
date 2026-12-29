| Method | Final accuracy (%) | Forgetting (pts) | vs full model |
|---|---:|---:|---:|
| **Hippocampal replay (ours)** | 77.5 [76.9, 78.1] | 24.0 [22.8, 25.1] |  |
| without scheduled replay | 78.1 [76.8, 79.5] | 22.0 [18.9, 25.0] | +0.6 (p=0.379) |
| without reinforcement | 77.3 [76.9, 77.7] | 23.1 [21.5, 24.6] | -0.2 (p=0.365) |
| without controlled forgetting | 77.8 [76.2, 79.5] | 20.5 [15.2, 25.9] | +0.3 (p=0.641) |
| forget weakest traces only | 73.4 [72.3, 74.6] | 28.9 [26.9, 30.9] | -4.1 (p=0.001) |
| forget consolidated traces only | 76.4 [74.6, 78.2] | 21.3 [16.2, 26.5] | -1.1 (p=0.202) |
| ER (balanced) | 76.7 [75.0, 78.4] | 24.6 [21.8, 27.4] | -0.8 (p=0.311) |
