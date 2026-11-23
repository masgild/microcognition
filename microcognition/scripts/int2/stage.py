"""Stage verified INT2-v2 weights for the same static app on localhost and Pages."""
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
FILES = [
    ("qwen.gguf",
     "f981de32aacd9654574bbea56c299e86a4ce455c991e6b93b7f0b4fa3815a904",
     "unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-BF16.gguf",
     "cedf89af31c9041b601fa58303285bc46d99c51baee1b13f5e919626ca526ee5"),
    ("potion.mci",
     "01616f16c2c9cbb1546023bb90ed18285de59a4c7af2d8e4198405ad30451d26",
     "minishlab/potion-base-2M/resolve/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da/model.safetensors",
     "f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8"),
    ("tinybert.mci",
     "78e8ab25744a8e3d4cefe6d8ded0f00b810c53dfa8599204ee6381a813dc2bd8",
     "cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc/model.safetensors",
     "a0e7364ddf91ff7028f1102e1b91ac7a72e3db4061241bd84efe45c72c9af03a"),
]
OLD_GPU_DIGESTS = (
    "290eec4c647cec12a95d6d5a8395d9bb1fee9f80cc13cd50948c085dfa7c72a7",
    "fc97398bab2deea3fc013f2ac8aee8e135eddb44a4fd112773019e17b06f99d9",
)
GPU_DIGESTS = {
    "qwen.gguf": "bc22185784f4b7e053e3ae11fba4db9e9ecd6919d63525b52bbf4e9678f00e25",
}
PRUNED_DIGESTS = {
    "qwen.gguf": "87e0c7753d991328a883739b837410be9d36dbdfebc76136a9864260b5d0e0e6",
}
WASM_Q4_DIGESTS = {
    "qwen.gguf": "c72c34d41b5d0906e1a7bcab7ba2bc243227306513cdd37f351f777b46dc4ce0",
}


def checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def download(url, path, accepted):
    with urlopen(url, timeout=180) as response, path.open("wb") as stream:
        shutil.copyfileobj(response, stream, 1 << 20)
    if checksum(path) not in accepted:
        raise ValueError(f"Unexpected SHA-256 for {url}")


def stage(from_source=False):
    folder = OUT / "int2-v2"
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest, remote, original in FILES:
        dest = folder / name
        gpu_digest = GPU_DIGESTS.get(name)
        pruned_digest = PRUNED_DIGESTS.get(name)
        q4_digest = WASM_Q4_DIGESTS.get(name)
        target_digest = q4_digest or pruned_digest or gpu_digest or digest
        accepted = tuple(d for d in (digest, *OLD_GPU_DIGESTS, gpu_digest, pruned_digest, q4_digest) if d) if gpu_digest else (digest,)
        actual = None
        if dest.exists():
            actual = checksum(dest)
            if actual == target_digest:
                continue
        with TemporaryDirectory(dir=folder) as tmp:
            candidate = Path(tmp) / name
            src = Path(tmp) / remote.rsplit("/", 1)[1]
            if actual in accepted:
                shutil.copyfile(dest, candidate)
            elif from_source:
                download("https://huggingface.co/" + remote, src, (original,))
                subprocess.run([sys.executable, str(Path(__file__).with_name("pack.py")), str(src), str(candidate), "--quartets"], check=True)
                if checksum(candidate) != digest:
                    raise ValueError(f"Packed {name} checksum mismatch")
            else:
                if gpu_digest:
                    try:
                        download(f"{PUBLIC}/int2-v2/{name}", candidate, accepted)
                    except ValueError:
                        download("https://github.com/masgild/microcognition/releases/download/int2-weights-v2/qwen.gguf", candidate, accepted)
                else:
                    download(f"{PUBLIC}/int2-v2/{name}", candidate, accepted)
            if gpu_digest and checksum(candidate) not in (gpu_digest, pruned_digest, q4_digest):
                from repack_gpu_layout import repack_gpu_layout
                _, _, converted = repack_gpu_layout(candidate, candidate)
                if converted != gpu_digest:
                    raise ValueError(f"Repacked {name} checksum mismatch")
            if pruned_digest and checksum(candidate) not in (pruned_digest, q4_digest):
                from prune_vocab import prune_gguf_to_existing_tokenizer
                prune_gguf_to_existing_tokenizer(candidate, folder / "tokenizer.json")
                if checksum(candidate) != pruned_digest:
                    raise ValueError(f"Vocab-pruned {name} checksum mismatch")
            if q4_digest and checksum(candidate) != q4_digest:
                from export_q4_0 import convert_to_q4_0
                convert_to_q4_0(candidate, candidate)
                if checksum(candidate) != q4_digest:
                    raise ValueError(f"WASM Q4_0 {name} checksum mismatch")
            candidate.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-source", action="store_true")
    args = parser.parse_args()
    stage(args.from_source)
