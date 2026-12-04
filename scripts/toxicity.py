"""L2 分类层: Horizon-Labs/multilingual-toxicity-small (ModernBERT, 多标签 7 类), ONNX CPU 推理。

不依赖 torch: transformers 只用来读 tokenizer 与 config, 前向走 onnxruntime。
输入是逐行语料 -> 输出概率, 全过程不打印任何原文。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TOXICITY_DIR  # noqa: E402


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class ToxicityScorer:
    def __init__(self, model_dir: Path | str = TOXICITY_DIR, max_len: int = 96,
                 threads: int | None = None, quantized: bool = True):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.model_dir = Path(model_dir)
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        id2label = {int(k): v for k, v in cfg.get("id2label", {}).items()}
        self.labels = [id2label[i] for i in sorted(id2label)]
        self.multilabel = cfg.get("problem_type") != "single_label_classification"

        onnx_name = "onnx/model_quantized.onnx" if quantized else "onnx/model.onnx"
        onnx_path = self.model_dir / onnx_name
        if not onnx_path.exists():
            alt = self.model_dir / "onnx/model.onnx"
            if not alt.exists():
                raise FileNotFoundError(f"缺 ONNX 权重: {onnx_path} / {alt}; 先跑 fetch_models.py toxicity")
            onnx_path = alt

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        n_threads = threads or max(1, (os.cpu_count() or 4) - 1)
        so.intra_op_num_threads = n_threads
        so.inter_op_num_threads = 1

        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.max_len = max_len
        self.quantized = "quantized" in onnx_path.name
        self.meta = {
            "onnx": onnx_path.name, "quantized": self.quantized, "labels": self.labels,
            "multilabel": self.multilabel, "inputs": self.input_names, "outputs": self.output_names,
            "threads": n_threads, "max_len": max_len, "params": cfg.get("num_hidden_layers"),
        }

    def score(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="np")
        feed = {}
        for name in self.input_names:
            if name in enc:
                feed[name] = np.ascontiguousarray(enc[name])
            elif name == "position_ids":
                n = enc["input_ids"].shape[1]
                feed[name] = np.tile(np.arange(n, dtype=np.int64), (enc["input_ids"].shape[0], 1))
            else:
                raise KeyError(f"ONNX 需要未知输入: {name}")
        logits = self.sess.run(None, feed)[0]
        probs = _sigmoid(logits) if self.multilabel else _softmax(logits)
        return probs.astype(np.float32)

    def score_batches(self, texts, batch_size: int = 64):
        buf: list[str] = []
        for t in texts:
            buf.append(t)
            if len(buf) >= batch_size:
                yield self.score(buf)
                buf = []
        if buf:
            yield self.score(buf)

    def distribution(self, probs: np.ndarray, bins: int = 10) -> dict[str, list[int]]:
        out = {}
        for j, lab in enumerate(self.labels):
            h, _ = np.histogram(probs[:, j], bins=bins, range=(0.0, 1.0))
            out[lab] = [int(x) for x in h]
        return out


if __name__ == "__main__":
    s = ToxicityScorer()
    print("[model]", json.dumps(s.meta, ensure_ascii=False))
