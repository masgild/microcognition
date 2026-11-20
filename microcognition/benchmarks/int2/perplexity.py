"""Teacher-forced test on 16 evenly spaced windows of decoded WikiText-2 raw test text."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from llama_cpp import Llama

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("gguf", type=Path)
parser.add_argument("text", type=Path)
args = parser.parse_args()
model = Llama(model_path=str(args.gguf), n_ctx=128, n_batch=128, logits_all=True,
              n_threads=8, seed=42, verbose=False)
data = args.text.read_bytes()
tokens = model.tokenize(data, add_bos=False, special=False)
losses = []
for offset in np.linspace(0, len(tokens) - 128, 16, dtype=int):
    window = tokens[offset:offset + 128]
    model.reset()
    model.eval(window[:-1])
    scores = model.scores[63:127].astype(np.float64)
    logits = scores - scores.max(axis=1, keepdims=True)
    nll = np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(64), window[64:]]
    losses.append(nll.mean())
print(json.dumps({"textSha256": hashlib.sha256(data).hexdigest(), "tokens": 1024,
                  "meanNll": float(np.mean(losses)), "perplexity": float(np.exp(np.mean(losses)))}, indent=2))
