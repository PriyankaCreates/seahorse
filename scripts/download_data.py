"""Download MNIST and Fashion-MNIST (original gzipped IDX files, ~41 MB) and verify SHA-256.

    python scripts/download_data.py            # -> data/mnist/ and data/fashion/
    python scripts/download_data.py --cifar    # also CIFAR-10/100 (binary, 2 x 163 MB) and CIFAR-10N/100N labels
"""
import _common  # noqa: F401
import argparse
import hashlib
import tarfile
import time
import urllib.request

from seahorse.data import DATA_DIR, FILES

SOURCES = {
    "mnist": "https://ossci-datasets.s3.amazonaws.com/mnist",  # PyTorch's mirror of the original files
    "fashion": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com",  # Zalando Research
}
SHA256 = {
    "mnist/train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "mnist/train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "mnist/t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "mnist/t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "fashion/train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "fashion/train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "fashion/t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "fashion/t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


CIFAR = {
    # Krizhevsky's official binary release (no pickle inside)
    "cifar10/cifar-10-binary.tar.gz": ("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
                                       "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"),
    # CIFAR-10N human annotations (Wei et al., ICLR 2022), from the authors' repository
    "cifar10n/CIFAR-10_human.pt": ("https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-10_human.pt",
                                   "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310"),
    "cifar100/cifar-100-binary.tar.gz": ("https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz",
                                         "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec"),
    "cifar100n/CIFAR-100_human.pt": ("https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-100_human.pt",
                                     "bd2d80409754d420292d622e15e25248ba21e37d27429efac49c8da723f44394"),
}


def fetch(url, rel, sha):
    out = DATA_DIR / rel
    if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == sha:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise IOError(f"checksum mismatch for {rel}")
            out.write_bytes(data)
            print("ok", rel)
            return out
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", action="store_true", help="also download CIFAR-10/100 and the CIFAR-10N/100N labels")
    a = ap.parse_args()
    for name, base in SOURCES.items():
        for fname in FILES.values():
            rel = f"{name}/{fname}"
            fetch(f"{base}/{fname}", rel, SHA256[rel])
    if a.cifar:
        for rel, (url, sha) in CIFAR.items():
            fetch(url, rel, sha)
        for name, folder in [("cifar10", "cifar-10-batches-bin"), ("cifar100", "cifar-100-binary")]:
            if not (DATA_DIR / name / folder).exists():
                with tarfile.open(DATA_DIR / name / f"{name.replace('cifar', 'cifar-')}-binary.tar.gz") as t:
                    t.extractall(DATA_DIR / name, filter="data")


if __name__ == "__main__":
    main()
