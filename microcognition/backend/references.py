"""Conservative offline title retrieval for analytical questions."""

import json
import re

from backend.models.runtime import ROOT

STOP = set(
    "a an the to why when what how is are does do has can me you your it tell please about explain of in and on earths".split()
)


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


class ReferenceIndex:
    def __init__(self, path=ROOT / "references/spaceplace.json"):
        self.entries = [
            (terms(item["title"]), item) for item in json.loads(path.read_text())
        ]

    def find(self, question):
        query = terms(question)
        if not query or len(query) > 20:
            return None
        candidates = [
            (len(query & keys) / len(query | keys), entry)
            for keys, entry in self.entries
            if keys
        ]
        score, entry = max(candidates, key=lambda pair: pair[0], default=(0, None))
        return entry if score >= 0.65 else None
