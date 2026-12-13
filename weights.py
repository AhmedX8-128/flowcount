"""Fetch only the two supported Ultralytics artifacts on explicit request."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

FILES = {
    "yolo11n": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11s": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
}
BASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
MODELS = Path(__file__).resolve().parent / "models"


def verified(name, folder=MODELS):
    if name not in FILES:
        raise ValueError("Unknown model")
    path = folder / (name + ".pt")
    if not path.is_file():
        raise FileNotFoundError(f"Run python weights.py {name} first.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected model checksum for {name}. Check the source.")
    return path


def install(name, folder=MODELS):
    if name not in FILES:
        raise ValueError("Unknown model")
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / (name + ".pt")
    if not dest.exists():
        with urlopen(BASE + dest.name, timeout=60) as res:
            data = res.read(32 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != FILES[name]:
            raise ValueError("Unexpected download checksum.")
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(dest)
    return verified(name, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=FILES, default="yolo11n", nargs="?")
    print(install(parser.parse_args().name))
