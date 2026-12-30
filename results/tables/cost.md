Mean wall-clock seconds per run, one CPU thread, same load for every method.

| Benchmark | DER++ time per run | Seahorse + DER++ time per run | Extra time | ER | Seahorse |
|---|---:|---:|---:|---:|---:|
| Split MNIST (MLP) | 5.6 s | 6.4 s | +16% | 4.0 s | 4.6 s |
| CIFAR-10N (CNN) | 344.7 s | 345.6 s | +0% | 236.0 s | 245.4 s |

Extra memory: 24 bytes per stored image (stability, last review, review count), 0.8% of an MNIST image and 0.20% of a CIFAR image as stored (float32). No extra forward or backward passes: the recall test reuses the replay forward pass.
