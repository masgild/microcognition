"""Stage verified SmolLM2-360M-Instruct Q8_0 and INT2 encoder weights for localhost and Pages."""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "microcognition/frontend/public"
PUBLIC = "https://masgild.github.io/microcognition"

SMOLLM_DIR = "smollm2-360m-instruct"
GGUF_REPO = "bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec"
TOKENIZER_REPO = "HuggingFaceTB/SmolLM2-360M-Instruct/resolve/a10cc1512eabd3dde888204e902eca88bddb4951"
GENERATOR_FILES = [
    (GGUF_REPO, "SmolLM2-360M-Instruct-Q8_0.gguf", "c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b"),
    (TOKENIZER_REPO, "tokenizer.json", "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
    (TOKENIZER_REPO, "tokenizer_config.json", "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"),
]

ENCODERS = [
    ("potion.mci",
     "01616f16c2c9cbb1546023bb90ed18285de59a4c7af2d8e4198405ad30451d26",
     "minishlab/potion-base-2M/resolve/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da/model.safetensors",
     "f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8"),
    ("tinybert.mci",
     "78e8ab25744a8e3d4cefe6d8ded0f00b810c53dfa8599204ee6381a813dc2bd8",
     "cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc/model.safetensors",
     "a0e7364ddf91ff7028f1102e1b91ac7a72e3db4061241bd84efe45c72c9af03a"),
]


TOKENIZERS = {
    "potion": {
        "tokenizer.json": "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
        "tokenizer_config.json": "6725995e3ab3039857ff5bd99178a7cdf42863abb04449e7bb31feb1f55fe567",
    },
    "tinybert": {
        "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    },
}


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def download(url: str, path: Path, expected: str):
    with urlopen(url, timeout=180) as response, path.open("wb") as stream:
        shutil.copyfileobj(response, stream, 1 << 20)
    if checksum(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {url}")


def stage_files(directory, files):
    directory.mkdir(parents=True, exist_ok=True)
    for repo, name, digest in files:
        dest = directory / name
        if dest.exists() and checksum(dest) == digest:
            continue
        with TemporaryDirectory(dir=directory) as tmp:
            candidate = Path(tmp) / name
            download(f"https://huggingface.co/{repo}/{name}", candidate, digest)
            candidate.replace(dest)


def stage(from_source: bool = False):
    stage_files(OUT / SMOLLM_DIR, GENERATOR_FILES)
    folder = OUT / "int2-v2"
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest, remote, original in ENCODERS:
        repo = remote.rsplit("/", 1)[0]
        model = Path(name).stem
        stage_files(folder / model, [(repo, file, sha) for file, sha in TOKENIZERS[model].items()])
        dest = folder / name
        if dest.exists() and checksum(dest) == digest:
            continue
        with TemporaryDirectory(dir=folder) as tmp:
            candidate = Path(tmp) / name
            if from_source:
                src = Path(tmp) / remote.rsplit("/", 1)[1]
                download("https://huggingface.co/" + remote, src, original)
                subprocess.run([sys.executable, str(Path(__file__).with_name("pack.py")), str(src), str(candidate), "--quartets"], check=True)
                if checksum(candidate) != digest:
                    raise ValueError(f"Packed {name} checksum mismatch")
            else:
                download(f"{PUBLIC}/int2-v2/{name}", candidate, digest)
            candidate.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-source", action="store_true")
    args = parser.parse_args()
    stage(args.from_source)
