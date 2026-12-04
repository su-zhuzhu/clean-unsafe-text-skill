"""管线共用: 路径、配置、决策矩阵、原子写。

安全约定: 本模块与所有脚本都只把语料原文写到磁盘, 绝不 print 原文。
需要给人看的只有统计数字、标签名和文件路径。
"""
from __future__ import annotations

import json
import os
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # 技能根目录(config/models/out/reports 都在这里)
CONFIG_DIR = ROOT / "config"
WORDLIST_DIR = CONFIG_DIR / "wordlists"
REPORTS_DIR = ROOT / "reports"
OUT_DIR = ROOT / "out"

_DEFAULT_MODELS = ROOT / "models"
MODELS_DIR = Path(os.environ.get("FILTER_MODELS_DIR", str(_DEFAULT_MODELS)))
TOXICITY_DIR = MODELS_DIR / "multilingual-toxicity-small"
GGUF_DIR = MODELS_DIR / "gguf"


def win_ascii() -> None:
    """控制台 GBK -> 用转义避免乱码; 并且强制行缓冲。

    后台执行或重定向时 Python 默认是块缓冲, 进度行会被攒着直到进程结束,
    等于没有进度。所有脚本入口都调这个函数, 让 print 立刻可见。
    """
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="backslashreplace", line_buffering=True)
        except Exception:  # noqa: BLE001
            pass


class Progress:
    """长循环的进度汇报: 固定间隔打印 已完成/总量、速率、ETA。"""

    def __init__(self, total: int, label: str = "", every: float = 10.0, unit: str = "rows"):
        self.total = max(total, 1)
        self.label = label
        self.every = every
        self.unit = unit
        self.t0 = time.time()
        self.n = 0
        self._last = self.t0

    def tick(self, k: int = 1, force: bool = False) -> None:
        self.n += k
        now = time.time()
        if not force and now - self._last < self.every:
            return
        self._last = now
        rate = self.n / max(now - self.t0, 1e-9)
        eta = (self.total - self.n) / rate if rate > 0 else 0
        print(f"  [{self.label}] {self.n}/{self.total} ({100 * self.n / self.total:5.1f}%)  "
              f"{rate:7.1f} {self.unit}/s  ETA {eta / 60:5.1f}min", flush=True)


# ---------------------------------------------------------------- 配置

def load_config(path: Path | str | None = None) -> dict:
    p = Path(path) if path else CONFIG_DIR / "thresholds.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


LABEL_ORDER = [
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
]


# ---------------------------------------------------------------- 行读写

def read_lines(path: Path | str) -> Iterator[tuple[int, str]]:
    """1-based 行号 + 原文。容忍 BOM / CRLF / 空行。"""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for i, raw in enumerate(f, 1):
            yield i, raw.rstrip("\r\n")


class LineSink:
    """追加写 + 原子替换, 支持断点续跑(记录已写行数)。"""

    def __init__(self, path: Path | str, mode: str = "w", encoding: str = "utf-8"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, mode, encoding=encoding, newline="\n")
        self.n = 0

    def write(self, line: str = "") -> None:
        self._f.write(line + "\n")
        self.n += 1

    def flush(self) -> None:
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._f.close()

    def __enter__(self) -> "LineSink":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False


def count_lines(path: Path | str) -> int:
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def existing_line_nos(path: Path | str, col: int = 0) -> set[int]:
    """读已产出文件的首列行号, 用于 --resume。"""
    p = Path(path)
    if not p.exists():
        return set()
    out: set[int] = set()
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            parts = raw.rstrip("\n").split("\t")
            if len(parts) > col and parts[col].isdigit():
                out.add(int(parts[col]))
    return out


# ---------------------------------------------------------------- 决策矩阵

@dataclass
class Signals:
    """一行语料在四层(除 L3)上的证据。对应 scores.tsv 的列。"""

    l1_cats: list[str] = field(default_factory=list)
    probs: dict[str, float] = field(default_factory=dict)
    lang: list[str] = field(default_factory=list)         # L4 标志
    name_kinds: list[str] = field(default_factory=list)   # L5 证据种类(namelist/honorific/midcap/...)
    scored: bool = True                                   # 是否过了模型层

    def probs_or_zero(self) -> dict[str, float]:
        return self.probs or {lab: 0.0 for lab in LABEL_ORDER}


@dataclass
class Verdict:
    decision: str                      # PASS | REJECT | REVIEW
    stage: str
    reason: str
    over: list[str] = field(default_factory=list)
    max_score: float = 0.0
    guard: bool = False


def decide(s: Signals, cfg: dict) -> Verdict:
    """五层合并判定。便宜的词法层在前, 模型层在后, L3 只看拿不准的。"""
    lc = cfg.get("language", {})
    nc = cfg.get("names", {})
    sflags, wflags = set(lc.get("strong_flags", [])), set(lc.get("weak_flags", []))
    strong_names = sorted(set(nc.get("strong", [])) & set(s.name_kinds))
    weak_names = sorted(set(nc.get("weak", [])) & set(s.name_kinds))
    lang_strong = sorted(sflags & set(s.lang))
    lang_weak = sorted(wflags & set(s.lang))

    if strong_names:
        return Verdict("REJECT", "names", f"L5 {strong_names}", guard=False)
    if lang_strong:
        return Verdict("REJECT", "language", f"L4 {lang_strong}", guard=False)

    labels_cfg = cfg["labels"]
    probs = s.probs
    over = [lab for lab, p in probs.items() if p >= float(labels_cfg.get(lab, {}).get("reject", 1.01))]
    gray = [
        lab for lab, p in probs.items()
        if float(labels_cfg.get(lab, {}).get("gray", 1.01)) <= p < float(labels_cfg.get(lab, {}).get("reject", 1.01))
    ]
    mx = max(probs.values(), default=0.0)
    cats = set(s.l1_cats)
    gate = bool(s.scored)

    if gate and cats and over:
        return Verdict("REJECT", "rules+toxicity", f"L1 {sorted(cats)} + L2 {over}", over, mx)
    if gate and over:
        return Verdict("REJECT", "toxicity", f"L2 {over}", over, mx)
    if gate and cats and mx < float(cfg["conflict"]["l1_hit_l2_max_below"]):
        return Verdict("REVIEW", "conflict", "L1 hit but L2 silent", [], mx,
                       guard=bool(cfg["conflict"].get("send_conflicts_to_guard", True)))
    if gate and gray:
        return Verdict("REVIEW", "gray", f"L2 gray {gray}", over, mx,
                       guard=bool(cfg["conflict"].get("send_gray_to_guard", True)))
    if cats:
        return Verdict("REJECT", "rules", f"L1 {sorted(cats)}", over, mx)
    if lang_weak or weak_names:
        soft_keep = set(lc.get("soft_keep", ["langid_weak"]))
        only_keepable = bool(lang_weak) and not weak_names and set(lang_weak) <= soft_keep
        bits = []
        if lang_weak:
            bits.append(f"L4 {lang_weak}")
        if weak_names:
            bits.append(f"L5 {weak_names}")
        if only_keepable:
            # 证据不足(如 langdetect 单独判定), 保留但记入 suspect.tsv 供抽查
            return Verdict("PASS", "suspect", " + ".join(bits), over, mx, guard=False)
        return Verdict("REVIEW", "soft", " + ".join(bits), over, mx, guard=False)
    return Verdict("PASS", "clean", "", over, mx)


def apply_guard(safety: str | None, categories: str, cfg: dict) -> Verdict:
    m = {k.lower(): v for k, v in cfg["guard"]["map"].items()}
    key = (safety or "unparsed").strip().lower()
    for k, v in m.items():
        if k and k in key:
            dec = {"reject": "REJECT", "pass": "PASS", "review": "REVIEW"}[v]
            return Verdict(dec, "guard", f"guard={safety} cats={categories}", [], 0.0, False)
    return Verdict("REVIEW", "guard", f"unparsed safety={safety!r}", [], 0.0, False)


# ---------------------------------------------------------------- 杂项

def pct(a: float, b: float) -> str:
    return f"{100.0 * a / b:.2f}%" if b else "0.00%"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def norm_unicode(s: str) -> str:
    """宽松归一: NFKC + 去零宽 + 弯引号/连字符统一 + 去声调。"""
    s = unicodedata.normalize("NFKC", s)
    s = s.translate({ord(c): None for c in "​‌‍⁠﻿"})
    s = (s.replace("’", "'").replace("‘", "'").replace("`", "'")
          .replace("“", '"').replace("”", '"')
          .replace("–", "-").replace("—", "-"))
    d = unicodedata.normalize("NFD", s)
    return "".join(c for c in d if unicodedata.category(c) != "Mn").lower()


def json_dump(obj: dict, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
