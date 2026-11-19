"""Fetch the pinned CPU checkpoints once. Verify files before promoting them."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get("MICROCOGNITION_WEIGHTS", ROOT.parent / ".cache/models"))


def valid(path, metadata):
    if not path.exists() or path.stat().st_size != metadata["size"]:
        return False
    lfs = metadata.get("lfs")
    digest = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest() == (lfs["sha256"] if lfs else metadata["blobId"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Also fetch the FP16 Qwen baseline for CPU quality comparison",
    )
    reference = parser.parse_args().reference
    for role, config in yaml.safe_load(
        (ROOT / "configs/models.yaml").read_text()
    ).items():
        repo, rev = config["checkpoint"], config["revision"]
        response = requests.get(
            f"https://huggingface.co/api/models/{repo}/revision/{rev}",
            params={"blobs": "true"},
            timeout=30,
        )
        response.raise_for_status()
        info = response.json()
        assert info["sha"] == rev
        files = {entry["rfilename"]: entry for entry in info["siblings"]}
        names = (
            [config["artifact"]]
            if role == "shared"
            else ["config.json", "tokenizer.json", "model.safetensors"]
        )
        if role == "shared" and reference:
            names.append("qwen2.5-0.5b-instruct-fp16.gguf")
        if role == "evaluator":
            names += [config["artifact"], "onnx/model.onnx"]
        if role == "interpreter":
            names += [
                "modules.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ]
        for name in names:
            path = WEIGHTS / config["directory"] / name
            if valid(path, files[name]):
                continue
            if path.exists():
                raise ValueError(f"Existing artifact failed verification: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                try:
                    with requests.get(
                        f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                        stream=True,
                        timeout=90,
                    ) as download:
                        download.raise_for_status()
                        for block in download.iter_content(1048576):
                            out.write(block)
                    out.flush()
                    if not valid(tmp, files[name]):
                        raise ValueError(f"Digest mismatch for {name}")
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        print(f"Verified {role} {repo}@{rev}", flush=True)


if __name__ == "__main__":
    main()
