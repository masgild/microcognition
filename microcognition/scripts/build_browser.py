"""Stage the browser Python distribution and the same application sources Pages runs."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend/public/browser"
CACHE = ROOT.parent / ".cache/pages-assets"
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/"
PACKAGES = ["fastapi", "sqlite3", "numpy", "pyyaml", "tzdata", "ssl", "httpx", "httpcore", "certifi"]
PDF = "https://files.pythonhosted.org/packages/fe/dd/8f03e0a5788a5d1feb4550617c3e6db5e9099eaee248a3e482ddaeacbbb0/pypdf-6.13.1-py3-none-any.whl"


def asset(url, name, digest=None):
    cache = CACHE / hashlib.sha256(url.encode()).hexdigest()
    data = cache.read_bytes() if cache.exists() else None
    if data is None or digest and hashlib.sha256(data).hexdigest() != digest:
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if digest and hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        cache.write_bytes(data)
    (OUT / name).write_bytes(data)
    return data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    packages = json.loads(asset(PYODIDE + "pyodide-lock.json", "pyodide-lock.json"))["packages"]
    names = set()

    def include(name):
        name = name.replace("_", "-")
        if name not in names:
            names.add(name)
            for dep in packages[name]["depends"]:
                include(dep)

    for name in PACKAGES:
        include(name)
    jobs = [(PYODIDE + name, name, None) for name in
            ("pyodide.js", "pyodide.mjs", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip")]
    for name in sorted(names):
        item = packages[name]
        jobs.append((PYODIDE + item["file_name"], item["file_name"], item["sha256"]))
    jobs.append((PDF, "pypdf.whl", "e555e4ce3f561ef069307622f1374136ba964ca6ca24f24158701decaf83ed9b"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda args: asset(*args), jobs))
    with ZipFile(OUT / "app.zip", "w", compression=ZIP_DEFLATED) as archive:
        for pattern in ("backend/**/*.py", "configs/*", "references/*.json", "browser/*.py"):
            for path in sorted(ROOT.glob(pattern)):
                if path.is_file():
                    entry = ZipInfo(path.relative_to(ROOT).as_posix())
                    archive.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED)
    wasm_src = ROOT / "frontend/node_modules/@wllama/wllama/esm/wasm/wllama.wasm"
    if wasm_src.exists():
        wasm_dir = ROOT / "frontend/public/wasm"
        wasm_dir.mkdir(parents=True, exist_ok=True)
        (wasm_dir / "wllama.wasm").write_bytes(wasm_src.read_bytes())


if __name__ == "__main__":
    main()
