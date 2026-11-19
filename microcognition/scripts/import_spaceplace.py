"""Rebuild the optional local science reference index from NASA's topic menus."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.parse import urljoin
import re

import requests
from bs4 import BeautifulSoup

BASE = "https://spaceplace.nasa.gov"


def document(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return BeautifulSoup(response.content, "html.parser")


def extract(url):
    soup = document(url)
    label = soup.find("strong", string=re.compile("The Short Answer", re.I))
    if not label:
        return None
    body = label.parent.find_next_sibling()
    heading = soup.find("h1")
    if heading and body:
        return dict(
            title=heading.get_text(" ", strip=True),
            url=url,
            text=" ".join(body.stripped_strings),
        )


if __name__ == "__main__":
    urls = set()
    for menu in ("earth", "space"):
        urls.update(
            urljoin(BASE, a["href"])
            for a in document(f"{BASE}/menu/{menu}/").select("a[href]")
            if re.fullmatch(r"/[a-z0-9-]+/en/", a["href"])
        )
    with ThreadPoolExecutor(max_workers=6) as pool:
        items = [item for item in pool.map(extract, sorted(urls)) if item]
    target = Path(__file__).resolve().parents[1] / "references/spaceplace.json"
    target.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n")
    print(f"Indexed {len(items)} published answers")
