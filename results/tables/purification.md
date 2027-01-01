Final accuracy (%), mean of 5 seeds. In brackets, the share of mislabelled images in the final memory (for DER++ and Seahorse + DER++ on CIFAR-10N, from seeds 0 to 2 of the forgetting analysis).

| Stream | DER++ | SPR-style purification | CNLL-style purification | Seahorse + DER++ | Seahorse minus best purifier |
|---|---:|---:|---:|---:|---:|
| MNIST, 30% flips | 77.3 (30%) | 79.0 (10%) | 82.2 (6%) | 89.6 (9%) | +7.3 (p<0.001) |
| Fashion, similar classes (30%) | 68.1 (17%) | 65.8 (10%) | 65.5 (9%) | 68.5 (14%) | +2.7 (p=0.596) |
| CIFAR-10N, one annotator | 36.7 (16%) | 40.7 (9%) | 39.5 (7%) | 41.7 (13%) | +1.0 (p=0.413) |
| CIFAR-10N, worst labels | 31.7 (40%) | 32.6 (30%) | 34.1 (24%) | 36.2 (31%) | +2.1 (p=0.332) |
