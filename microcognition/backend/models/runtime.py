"""One process, three model instances. No inference-time network access."""

from __future__ import annotations

import json
import os
import re
import struct
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = Path(os.environ.get("MICROCOGNITION_WEIGHTS", ROOT.parent / ".cache/models"))
MODEL_CONFIG = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
_SPECIAL_TOKEN_RE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")
_PLAIN_ROLE_RE = re.compile(r"(?im)^(system|user|assistant):")


def escape_special_tokens(text: str) -> str:
    """Neutralize ChatML and plain-transcript role markers in untrusted text."""
    escaped = _SPECIAL_TOKEN_RE.sub(r"< |\1| >", text)
    escaped = escaped.replace("</s>", "< /s >")
    return _PLAIN_ROLE_RE.sub(r"\1 :", escaped)


def parameter_count(path: Path) -> int:
    """Read shape metadata, without loading a second copy of any weights."""
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    return sum(
        int(np.prod(v["shape"]))
        for k, v in header.items()
        if k != "__metadata__" and v["dtype"].startswith(("F", "BF"))
    )


class InferenceStopped(Exception):
    def __init__(self, partial: dict | None = None):
        super().__init__("Local inference stopped")
        self.partial = partial


class Runtime:
    def __init__(self, threads: int = 4, *, interpret=True, evaluate=True):
        from llama_cpp import Llama
        from model2vec import StaticModel

        start = time.perf_counter()
        self.threads = threads
        self.model_lock = threading.RLock()
        self.embed_lock = threading.RLock()
        self._grammars: dict[tuple[str, ...], object] = {}
        self.potion = (
            StaticModel.from_pretrained(
                str(WEIGHTS / MODEL_CONFIG["interpreter"]["directory"])
            )
            if interpret
            else None
        )
        if evaluate:
            self.load_evaluator()
        self.llm = Llama(
            model_path=str(
                WEIGHTS
                / MODEL_CONFIG["shared"]["directory"]
                / MODEL_CONFIG["shared"]["artifact"]
            ),
            n_ctx=MODEL_CONFIG["shared"]["context_tokens"],
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=0,
            seed=42,
            verbose=False,
        )
        self.loaded_ms = (time.perf_counter() - start) * 1000
        from llama_cpp import llama_model_n_params

        llama_parameters = int(llama_model_n_params(self.llm._model.model))
        self.counts = {
            role: (llama_parameters if role == "shared" else cfg.get("parameters"))
            or parameter_count(WEIGHTS / cfg["directory"] / "model.safetensors")
            for role, cfg in MODEL_CONFIG.items()
        }

    def load_evaluator(self):
        # The evaluator is very small: one ORT worker avoids thread-pool overhead.
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        eval_dir = WEIGHTS / MODEL_CONFIG["evaluator"]["directory"]
        self.evaluator = ort.InferenceSession(
            str(eval_dir / MODEL_CONFIG["evaluator"]["artifact"]),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.eval_tokenizer = Tokenizer.from_file(str(eval_dir / "tokenizer.json"))
        self.eval_tokenizer.enable_truncation(max_length=512)
        self.eval_tokenizer.enable_padding()

    @lru_cache(maxsize=512)
    def embed(self, text: str) -> tuple[float, ...]:
        with self.embed_lock:
            vector = self.potion.encode([text])[0]
        return tuple(float(x) for x in vector)

    def relevance(self, query: str, passage: str) -> tuple[float, float]:
        encoded = self.eval_tokenizer.encode(query, passage)
        values = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([encoded.type_ids], dtype=np.int64),
        }
        feed = {item.name: values[item.name] for item in self.evaluator.get_inputs()}
        infer = time.perf_counter()
        result = self.evaluator.run(None, feed)[0]
        inference_ms = (time.perf_counter() - infer) * 1000
        return float(result.reshape(-1)[0]), inference_ms

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        with self.model_lock:
            return len(self.llm.tokenize(text.encode(), add_bos=False, special=False))

    def complete(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        threads: int,
        deadline: float,
        cancel: threading.Event,
        on_token: Callable[[str], None] | None = None,
        seed: int = 42,
        actions: list[str] | None = None,
        json_schema: dict | None = None,
    ) -> dict:
        import llama_cpp
        from llama_cpp import LlamaGrammar, StoppingCriteriaList

        def stopped(*_):
            return cancel.is_set() or time.perf_counter() >= deadline

        if stopped():
            raise InferenceStopped()
        processing_start = time.perf_counter()
        with self.model_lock:
            self.llm._ctx.set_n_threads(threads, threads)
            # Preserve the start and end of a long prompt, reserving output capacity.
            ids = self.llm.tokenize(prompt.encode(), add_bos=True, special=True)
            if MODEL_CONFIG["shared"].get("chat_format") == "plain":
                bos_fn = getattr(self.llm, "token_bos", None)
                bos_id = bos_fn() if callable(bos_fn) else -1
                if (
                    isinstance(bos_id, int)
                    and bos_id >= 0
                    and (not ids or ids[0] != bos_id)
                ):
                    ids = [bos_id] + ids
            n_ctx = self.llm.n_ctx()
            available = max(min(256, n_ctx // 2), n_ctx - max_tokens - 8)
            truncated = len(ids) > available
            if truncated:
                head = min(96, available // 3)
                tail = available - head
                ids = ids[:head] + (ids[-tail:] if tail > 0 else [])
            effective_max_tokens = min(max_tokens, max(8, n_ctx - len(ids) - 4))
            llama_cpp.llama_perf_context_reset(self.llm._ctx.ctx)
            start = time.perf_counter()
            first = None
            parts: list[str] = []
            grammar = None
            if json_schema is not None:
                grammar = LlamaGrammar.from_json_schema(json.dumps(json_schema), verbose=False)
            elif actions:
                key = tuple(actions)
                grammar = self._grammars.get(key)
                if grammar is None:
                    grammar = LlamaGrammar.from_string(
                        "root ::= "
                        + " | ".join(json.dumps(action) for action in actions),
                        verbose=False,
                    )
                    if all(re.fullmatch(r"[A-Z_]+", item) for item in actions):
                        self._grammars[key] = grammar
            for chunk in self.llm.create_completion(
                prompt=ids,
                max_tokens=effective_max_tokens,
                temperature=temperature,
                top_p=0.9,
                repeat_penalty=1.0 if actions else 1.12,
                seed=seed,
                stop=[
                    "</s>",
                    "<|im_end|>",
                    "<|im_start|>",
                    "|im_end|",
                    "<|endoftext|>",
                    "\nUser:",
                    "\nHuman:",
                    "\n### User",
                    "\n### Instruction",
                    "\n### Input",
                    "[INST]",
                ],
                stopping_criteria=StoppingCriteriaList([stopped]),
                stream=True,
                grammar=grammar,
            ):
                delta = chunk["choices"][0]["text"]
                if delta:
                    first = first or time.perf_counter()
                    parts.append(delta)
                    if on_token:
                        on_token(delta)
            elapsed = time.perf_counter() - start
            native = llama_cpp.llama_perf_context(self.llm._ctx.ctx)
            native_inference_ms = native.t_p_eval_ms + native.t_eval_ms
            response = "".join(parts).strip()
            tokens = (
                len(self.llm.tokenize(response.encode(), add_bos=False, special=False))
                if response
                else 0
            )
            result = {
                "text": response,
                "token_count": tokens,
                "inference_ms": native_inference_ms,
                "processing_ms": (time.perf_counter() - processing_start) * 1000,
                "generation_wall_ms": elapsed * 1000,
                "ttft_ms": (first - start) * 1000 if first else None,
                "tokens_per_second": tokens / elapsed if elapsed else None,
                "prompt_truncated": truncated,
                "prompt_tokens": len(ids),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if stopped():
                raise InferenceStopped(result)
            return result

    def metadata(self) -> dict:
        return {
            "ready": True,
            "device": "CPU",
            "network_required": False,
            "models": {
                role: {**cfg, "parameters": self.counts[role]}
                for role, cfg in MODEL_CONFIG.items()
            },
            "total_parameters": sum(self.counts.values()),
            "count_basis": "Runtime tensor elements reported by llama.cpp for the loaded GGUF model.",
            "shared_model_instances": 1,
            "load_ms": self.loaded_ms,
            "evaluator_threads": 1,
            "embedding_cache": self.embed.cache_info()._asdict(),
            "context_tokens": self.llm.n_ctx(),
        }
