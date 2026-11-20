"""Stage verified INT2 weights for the same static app on localhost and Pages."""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "microcognition/frontend/public/int2-v1"
PUBLIC = "https://masgild.github.io/microcognition/int2-v1/"
FILES = [
    ("qwen.gguf", "543d54abe018cea4607e140a199a1a9edd89c427f7f4f4856cbcf8265fc6fe44",
     "unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-BF16.gguf",
     "cedf89af31c9041b601fa58303285bc46d99c51baee1b13f5e919626ca526ee5"),
    ("potion.mci", "c0cbac68ffde59b5cc9f25770a10f7cb32ab838d9db6a3ae79c0405c5a242ed7",
     "minishlab/potion-base-2M/resolve/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da/model.safetensors",
     "f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8"),
    ("tinybert.mci", "4210e9668e7c8879dc4fd6438b125af6f269b88fdcd6765849493baf03c674b7",
     "cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc/model.safetensors",
     "a0e7364ddf91ff7028f1102e1b91ac7a72e3db4061241bd84efe45c72c9af03a"),
]


def checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def download(url, path, digest):
    with urlopen(url, timeout=180) as response, path.open("wb") as stream:
        shutil.copyfileobj(response, stream, 1 << 20)
    if checksum(path) != digest:
        raise ValueError(f"Unexpected SHA-256 for {url}")


def stage(from_source=False):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, digest, remote, original in FILES:
        dest = OUT / name
        if dest.exists() and checksum(dest) == digest:
            continue
        with TemporaryDirectory(dir=OUT) as tmp:
            candidate = Path(tmp) / name
            if from_source:
                src = Path(tmp) / remote.rsplit("/", 1)[1]
                download("https://huggingface.co/" + remote, src, original)
                subprocess.run([sys.executable, str(Path(__file__).with_name("pack.py")), str(src), str(candidate)], check=True)
                if checksum(candidate) != digest:
                    raise ValueError(f"Packed {name} checksum mismatch")
            else:
                download(PUBLIC + name, candidate, digest)
            candidate.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-source", action="store_true")
    stage(parser.parse_args().from_source)
