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
OUT = ROOT / "microcognition/frontend/public"
PUBLIC = "https://masgild.github.io/microcognition"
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
V2_DIGESTS = {
    "qwen.gguf": "f981de32aacd9654574bbea56c299e86a4ce455c991e6b93b7f0b4fa3815a904",
    "potion.mci": "01616f16c2c9cbb1546023bb90ed18285de59a4c7af2d8e4198405ad30451d26",
    "tinybert.mci": "78e8ab25744a8e3d4cefe6d8ded0f00b810c53dfa8599204ee6381a813dc2bd8",
}
OLD_GPU_DIGESTS = ("290eec4c647cec12a95d6d5a8395d9bb1fee9f80cc13cd50948c085dfa7c72a7",
                   "fc97398bab2deea3fc013f2ac8aee8e135eddb44a4fd112773019e17b06f99d9")
V2_GPU_DIGESTS = {
    "qwen.gguf": "bc22185784f4b7e053e3ae11fba4db9e9ecd6919d63525b52bbf4e9678f00e25",
}
FFN3072_DIGEST = "533bf4734594a270fbd87ad33b244860eb99368adfb367a069eb5288d1eb0124"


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


def stage(version, from_source=False):
    folder = OUT / f"int2-{version}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest, remote, original in FILES:
        if version == "v2":
            digest = V2_DIGESTS[name]
        dest = folder / name
        gpu_digest = V2_GPU_DIGESTS.get(name) if version == "v2" else None
        accepted = (digest, *OLD_GPU_DIGESTS, gpu_digest) if gpu_digest else (digest,)
        actual = None
        if dest.exists():
            actual = checksum(dest)
            if actual == (gpu_digest or digest):
                continue
        with TemporaryDirectory(dir=folder) as tmp:
            candidate = Path(tmp) / name
            src = Path(tmp) / remote.rsplit("/", 1)[1]
            if actual in accepted:
                shutil.copyfile(dest, candidate)
            elif from_source:
                download("https://huggingface.co/" + remote, src, (original,))
                subprocess.run([sys.executable, str(Path(__file__).with_name("pack.py")), str(src), str(candidate),
                                *(["--quartets"] if version == "v2" else [])], check=True)
                if checksum(candidate) != digest:
                    raise ValueError(f"Packed {name} checksum mismatch")
            else:
                if gpu_digest:
                    # The hosted site can serve either width. The release is always full-width.
                    try:
                        download(f"{PUBLIC}/int2-{version}/{name}", candidate, accepted)
                    except ValueError:
                        download("https://github.com/masgild/microcognition/releases/download/int2-weights-v2/qwen.gguf", candidate, accepted)
                else:
                    download(f"{PUBLIC}/int2-{version}/{name}", candidate, accepted)
            if gpu_digest and checksum(candidate) != gpu_digest:
                from repack_gpu_layout import repack_gpu_layout
                _, _, converted = repack_gpu_layout(candidate, candidate)
                if converted != gpu_digest:
                    raise ValueError(f"Repacked {name} checksum mismatch")
            candidate.replace(dest)


def install_ffn3072():
    """Install the experimental model in the built bundle, keeping the control available."""
    dest = OUT.parent / "dist/int2-v2/qwen.gguf"
    if checksum(dest) != V2_GPU_DIGESTS["qwen.gguf"]:
        raise ValueError("Build the original-width Pages assets before installing FFN-3072")
    cache = ROOT / ".cache/ffn3072"
    cache.mkdir(parents=True, exist_ok=True)
    artifact = cache / f"{FFN3072_DIGEST}.gguf"
    if not artifact.exists() or checksum(artifact) != FFN3072_DIGEST:
        from prune_ffn import build
        _, _, remote, digest = FILES[0]
        teacher = ROOT / ".cache/int2/qwen-bf16.gguf"
        with TemporaryDirectory(dir=cache) as tmp:
            if not teacher.exists() or checksum(teacher) != digest:
                teacher = Path(tmp) / "bf16.gguf"
                download("https://huggingface.co/" + remote, teacher, (digest,))
            candidate = Path(tmp) / "narrow.gguf"
            build(dest, candidate, teacher)
            if checksum(candidate) != FFN3072_DIGEST:
                raise ValueError("Pruned Qwen checksum mismatch")
            candidate.replace(artifact)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        replacement = Path(tmp) / dest.name
        shutil.copyfile(artifact, replacement)
        replacement.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-source", action="store_true")
    parser.add_argument("--version", choices=["v1", "v2"])
    parser.add_argument("--ffn3072-dist", action="store_true", help="Install the experimental weights in dist")
    args = parser.parse_args()
    if args.ffn3072_dist:
        install_ffn3072()
        sys.exit(0)
    for version in ([args.version] if args.version else ["v1", "v2"]):
        stage(version, args.from_source)
