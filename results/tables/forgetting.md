Means over seeds (5 on MNIST, 3 on CIFAR-10N). The other methods forget at random within the reservoir or the largest class.

| Stream | Method | Stream noise | Mislabelled in final memory | Share of forgetting triggered by failed recall | Mislabelled among those |
|---|---|---:|---:|---:|---:|
| MNIST, 10% flips | DER++ | 9.9% | 9.8% |  |  |
| MNIST, 10% flips | ER (reservoir) | 9.9% | 9.2% |  |  |
| MNIST, 10% flips | ER (balanced) | 9.9% | 9.0% |  |  |
| MNIST, 10% flips | Seahorse | 9.9% | 1.5% | 13% | 92% |
| MNIST, 10% flips | Seahorse + DER++ | 9.9% | 1.4% | 13% | 95% |
| MNIST, 30% flips | DER++ | 29.9% | 29.8% |  |  |
| MNIST, 30% flips | ER (reservoir) | 29.9% | 28.4% |  |  |
| MNIST, 30% flips | ER (balanced) | 29.9% | 30.3% |  |  |
| MNIST, 30% flips | Seahorse | 29.9% | 8.2% | 33% | 96% |
| MNIST, 30% flips | Seahorse + DER++ | 29.9% | 9.1% | 35% | 97% |
| CIFAR-10N, one annotator | DER++ | 17.2% | 16.1% |  |  |
| CIFAR-10N, one annotator | Seahorse + DER++ | 17.2% | 12.8% | 39% | 32% |
| CIFAR-10N, worst labels | DER++ | 39.9% | 40.0% |  |  |
| CIFAR-10N, worst labels | Seahorse + DER++ | 39.9% | 31.0% | 48% | 59% |
