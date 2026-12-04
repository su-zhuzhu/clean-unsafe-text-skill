"""L5 专名层: 剔除含具体人名/地名的语句。

拆两半, 贵的放后面:
  规则半(便宜, 与 L1/L4 一起前置):
     namelist/placelist  config/wordlists/{names,places}.txt 命中(含多词短语)  -> strong
     honorific           称谓词 + 大写词 ("Mr. Daniels")                        -> strong
     address             句首大写词且紧跟逗号/冒号 ("Michael, we have to ...")   -> strong
     capseq              连续大写短语 ("Liberty City", "Vespucci Beach")         -> strong
     midcap / vocative   句中单个大写词 / 逗号后单个大写词                        -> weak
  NER 半(bert-base-NER ONNX, 与 L2 同批跑):
     ner_per / ner_loc -> strong,  ner_misc -> weak

同形常用词(may/march/bill/christmas)靠两个机制降级:
  1) config/wordlists/name_allow.txt 显式例外
  2) build_case_stats(): 该词在语料里以小写大量出现 -> 当常用词处理
大写词若在英文词典里查不到, 视为强专名线索。

  python scripts/names.py check
  python scripts/names.py selftest
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_DIR, WORDLIST_DIR, load_config, norm_unicode  # noqa: E402

NER_DIR = MODELS_DIR / "bert-base-NER"
TOK_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
CAPSEQ_RE = re.compile(r"\b[A-Z][a-zà-ÿ]{1,}(?:[ \-][A-Z][a-zà-ÿ]{1,})+\b")
HONORIFIC_DEFAULT = {"mr", "mrs", "ms", "prof", "mayor", "sheriff", "captain", "sergeant",
                     "det", "detective", "sir", "maam", "lady", "lord", "judge", "chief"}
NER_KIND = {"PER": "ner_per", "LOC": "ner_loc", "MISC": "ner_misc"}


@dataclass
class NameResult:
    lists: list[str] = field(default_factory=list)
    honorific: list[str] = field(default_factory=list)
    address: list[str] = field(default_factory=list)
    capseq: list[str] = field(default_factory=list)
    midcap: list[str] = field(default_factory=list)
    vocative: list[str] = field(default_factory=list)
    interj: list[str] = field(default_factory=list)       # 句首+逗号但无专名证据(Okay,/Jesus,)
    per: list[str] = field(default_factory=list)
    loc: list[str] = field(default_factory=list)
    misc: list[str] = field(default_factory=list)
    ambiguous: list[str] = field(default_factory=list)

    def kinds(self, strong: set[str], weak: set[str]) -> tuple[list[str], list[str]]:
        have = []
        if self.lists:
            if any(x.startswith("place") for x in self.lists):
                have.append("placelist")
            if any(x.startswith("name") for x in self.lists):
                have.append("namelist")
        for name, lst in (("honorific", self.honorific), ("address", self.address),
                          ("capseq", self.capseq), ("midcap", self.midcap), ("vocative", self.vocative),
                          ("ner_per", self.per), ("ner_loc", self.loc), ("ner_misc", self.misc)):
            if lst:
                have.append(name)
        return [k for k in have if k in strong], [k for k in have if k in weak]

    @property
    def all_entities(self) -> list[str]:
        return (self.lists + self.honorific + self.address + self.capseq
                + self.per + self.loc + self.misc + self.vocative + self.midcap)[:8]


class NameSpotter:
    def __init__(self, cfg: dict | None = None, model_dir: Path | str = NER_DIR,
                 threads: int | None = None, use_ner: bool = True, case_stats: Counter | None = None,
                 rules_only: bool = False, vocab: set[str] | None = None,
                 cap_stats: Counter | None = None):
        self.cfg = cfg or load_config()
        nc = self.cfg.get("names", {})
        self.model_dir = Path(model_dir)
        self.max_len = int(nc.get("max_len", 64))
        self.amb_min = int(nc.get("ambiguous_lower_min", 15))
        self.min_len = int(nc.get("min_token_len", 3))
        self.strong_kinds = set(nc.get("strong", []))
        self.weak_kinds = set(nc.get("weak", []))
        self.honorifics = self._words(WORDLIST_DIR / "honorifics.txt") or HONORIFIC_DEFAULT
        # names.txt(你手工填) 与 names.auto.txt(label_candidates.py 生成) 一并加载
        self.names = self._union("names*.txt")
        self.places = self._union("places*.txt")
        self.allow = self._union("name_allow*.txt")
        self.name_phrases = self._union_phrases("names*.txt")
        self.place_phrases = self._union_phrases("places*.txt")
        self.vocab = vocab if vocab is not None else self._load_vocab()
        # 名单里多词条目的组成词也当专名(对话只提到姓氏 "Russo" 也能命中), 但只收
        # "不像普通英文词"的那些, 避免把 park/city/street 之类常用词拆进去造成大面积误删
        if nc.get("split_name_words", True):
            for ph in self.name_phrases:
                for w in ph.split():
                    if len(w) >= 4 and w not in self.honorifics and w not in self.allow \
                            and w not in self.vocab:
                        self.names.add(w)
        self.case_stats = case_stats or Counter()
        self.cap_stats = cap_stats or Counter()
        if self.cap_stats or self.vocab:
            # 单词类名单条目要有语料证据: 要么不是常用英文词, 要么确实在句中被大写过
            self.names = {w for w in self.names
                          if w not in self.vocab or self.cap_stats.get(w, 0) >= 1}
            self.places = {w for w in self.places
                           if w not in self.vocab or self.cap_stats.get(w, 0) >= 1}
        self.use_ner = use_ner and not rules_only
        self.sess = self.tok = None
        self.labels: list[str] = []
        if self.use_ner:
            self._load_ner(threads)

    # ------------------------------------------------------------ 资源

    @staticmethod
    def _read(p: Path) -> list[str]:
        """读名单文件并归一化: 小写 + 去重音(Aldo Méndez -> aldo mendez), 否则带重音的条目永远匹配不上。"""
        if not p.exists():
            return []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            return [norm_unicode(l.split("#", 1)[0].strip()) for l in f if l.strip()]

    @classmethod
    def _words(cls, p: Path) -> set[str]:
        return {w for w in cls._read(p) if w and " " not in w}

    @classmethod
    def _phrases(cls, p: Path) -> set[str]:
        return {w for w in cls._read(p) if len(w.split()) > 1}

    def _union(self, pattern: str) -> set[str]:
        out: set[str] = set()
        for p in sorted(WORDLIST_DIR.glob(pattern)):
            out |= {w for w in self._read(p) if w and " " not in w}
        return out

    def _union_phrases(self, pattern: str) -> set[str]:
        out: set[str] = set()
        for p in sorted(WORDLIST_DIR.glob(pattern)):
            out |= {w for w in self._read(p) if len(w.split()) > 1}
        return out

    @staticmethod
    def _load_vocab() -> set[str]:
        """L5 用"干净常用词表"判断词是否像专名; 大表里混了人名地名, 不能用于这个判据。"""
        d = MODELS_DIR / "vocab"
        for name in ("english_common.txt", "english_words.txt"):
            vf = d / name
            if vf.exists():
                with open(vf, "r", encoding="utf-8", errors="replace") as f:
                    return {l.strip() for l in f if l.strip()}
        return set()

    def _load_ner(self, threads) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        onnx = self.model_dir / "onnx" / "model.onnx"
        if not onnx.exists():
            onnx = self.model_dir / "model.onnx"
        if not onnx.exists():
            print(f"[L5] 缺 NER ONNX ({self.model_dir}) -> 只用规则模式")
            self.use_ner = False
            return
        cfgp = self.model_dir / "onnx" / "config.json"
        if not cfgp.exists():
            cfgp = self.model_dir / "config.json"
        id2label = {int(k): v for k, v in json.loads(cfgp.read_text(encoding="utf-8")).get("id2label", {}).items()}
        self.labels = [id2label[i] for i in sorted(id2label)]
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(2, (os.cpu_count() or 4) - 1)
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        tok_dir = self.model_dir / "onnx"
        if not (tok_dir / "tokenizer_config.json").exists():
            tok_dir = self.model_dir
        self.tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)

    @property
    def meta(self) -> dict:
        return {"ner": self.use_ner, "labels": self.labels, "names": len(self.names),
                "places": len(self.places), "allow": len(self.allow), "vocab": len(self.vocab),
                "honorifics": len(self.honorifics), "strong": sorted(self.strong_kinds),
                "weak": sorted(self.weak_kinds), "ambiguous_lower_min": self.amb_min}

    # ------------------------------------------------------------ NER

    def _ner_entities(self, texts: list[str]) -> list[list[tuple[str, str]]]:
        if not self.use_ner:
            return [[] for _ in texts]
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="np")
        feed = {n: np.ascontiguousarray(enc[n]) for n in self.input_names if n in enc}
        pred = self.sess.run(None, feed)[0].argmax(-1)
        out: list[list[tuple[str, str]]] = []
        for bi, text in enumerate(texts):
            e = self.tok(text, truncation=True, max_length=self.max_len).encodings[0]
            ids = e.ids if isinstance(e.ids, list) else e.ids()
            # tokenizers 0.22: word_ids/words 是属性(list); 旧版是方法。两种都吃下
            wseq = e.word_ids() if callable(e.word_ids) else e.word_ids
            wseq = list(wseq)
            toks = list(e.tokens() if callable(e.tokens) else e.tokens)
            marks = [self.labels[int(x)] for x in pred[bi, : len(ids)]]
            ents: list[list] = []
            cur: list | None = None
            for i in range(len(ids)):
                wid, mk = wseq[i], marks[i]
                if wid is None:
                    continue
                if mk.startswith("B-"):
                    if cur:
                        ents.append(cur)
                    cur = [mk[2:], [wid]]
                elif mk.startswith("I-") and cur and mk[2:] == cur[0] and wid - cur[1][-1] <= 1:
                    cur[1].append(wid)
                else:
                    if cur:
                        ents.append(cur)
                    cur = None
            if cur:
                ents.append(cur)
            rows = []
            for typ, wids in ents:
                group = []
                for w in dict.fromkeys(wids):
                    pieces = [toks[i].replace("##", "") for i in range(len(ids)) if wseq[i] == w and toks[i] != "[PAD]"]
                    joined = "".join(pieces).strip()
                    if joined:
                        group.append(joined)
                surface = " ".join(group).strip(" .,!?")
                if surface:
                    rows.append((typ, surface))
            out.append(rows)
        return out

    # ------------------------------------------------------------ 规则

    def _ambiguous(self, w: str) -> bool:
        wl = w.lower().strip("'")
        return wl in self.allow or self.case_stats.get(wl, 0) >= self.amb_min

    def _listed(self, w: str) -> bool:
        wl = w.lower().strip("'")
        return wl in self.names or wl in self.places

    def _nameish(self, w: str) -> bool:
        """不在英文词典里的大写词 => 更像专名。"""
        return bool(self.vocab) and w.lower().strip("'") not in self.vocab

    def rules_only_check(self, line: str) -> NameResult:
        r = NameResult()
        low = " " + norm_unicode(line) + " "
        toks = [(m.group(0), m.start()) for m in TOK_RE.finditer(line)]
        for i, (t, pos) in enumerate(toks):
            before = line[:pos].rstrip()
            sentence_start = (not before) or before[-1] in ".!?…\"'“‘"
            tl = t.lower().strip("'")
            if len(t) >= self.min_len and tl in self.names and not (sentence_start and self._ambiguous(t)):
                r.lists.append(f"name:{t}")
            if len(t) >= self.min_len and tl in self.places:
                r.lists.append(f"place:{t}")
            if i + 1 < len(toks) and tl in self.honorifics and toks[i + 1][0][0].isupper():
                nxt = toks[i + 1][0]
                (r.ambiguous if self._ambiguous(nxt) and not self._nameish(nxt) else r.honorific).append(nxt)
            if not t[0].isupper() or t.isupper() or len(t) < self.min_len:
                continue
            if self._ambiguous(t) and not self._nameish(t):
                r.ambiguous.append(t)
                continue
            after = line[pos + len(t):pos + len(t) + 1]
            evidence = (self._listed(t) or self.cap_stats.get(t.lower(), 0) >= 1 or self._nameish(t))
            if not sentence_start and before and before[-1] in ",;:，；":
                r.vocative.append(t)                              # ", Michael"
            elif sentence_start and after in ",;:" and evidence:
                r.address.append(t)                               # "Michael, we have to ..."
            elif sentence_start and after in ",;:":
                r.interj.append(t)                                # "Okay," "Jesus," -> 感叹语, 不删
            elif not sentence_start and evidence:
                r.midcap.append(t)
            else:
                r.ambiguous.append(t)
        # 连续大写短语: 至少一个词不在英文词典里(像专名), 且不是整串都在语料里高频小写出现的常用词
        for m in CAPSEQ_RE.finditer(line):
            parts = re.split(r"[ \-]", m.group(0))
            frequent = all(self.case_stats.get(p.lower(), 0) >= self.amb_min for p in parts)
            if len(parts) >= 2 and any(self._nameish(p) for p in parts) and not frequent:
                r.capseq.append(m.group(0))
        for w in self.name_phrases:
            if f" {w} " in low:
                r.lists.append(f"name*:{w}")
        for w in self.place_phrases:
            if f" {w} " in low:
                r.lists.append(f"place*:{w}")
        return r

    def check_batch(self, texts: list[str]) -> list[NameResult]:
        results = [self.rules_only_check(t) for t in texts]
        if not self.use_ner:
            return results
        for r, rows in zip(results, self._ner_entities(texts)):
            seen = {x.split(":", 1)[-1].lower() for x in r.lists}
            for typ, surface in rows:
                if len(surface) < self.min_len or surface.lower() in self.allow:
                    continue
                if any(s.lower() == surface.lower() for s in seen | set(r.honorific) | set(r.capseq)):
                    continue
                if typ in ("PER", "LOC") and self._ambiguous(surface) and not self._nameish(surface):
                    r.ambiguous.append(surface)
                    continue
                {"PER": r.per, "LOC": r.loc}.get(typ, r.misc).append(surface)
        return results

    def check(self, line: str) -> NameResult:
        return self.check_batch([line])[0]


def build_case_stats(lines, cap: int = 0) -> tuple[Counter, Counter]:
    """返回 (小写频次, 句中大写频次)。

    小写频次用来把 may/march/bill 这类同形常用词降级;
    句中大写频次是"这个词真的被当名字用"的证据 —— 只有句首大写不算证据(英文句子首字母都要大写)。
    """
    lower: Counter[str] = Counter()
    capmid: Counter[str] = Counter()
    n = 0
    for line in lines:
        n += 1
        if cap and n > cap:
            break
        for m in TOK_RE.finditer(line):
            t = m.group(0)
            before = line[:m.start()].rstrip()
            sent_start = (not before) or before[-1] in ".!?…"
            if t[0].islower():
                lower[t.lower()] += 1
            elif t[0].isupper() and not t.isupper() and not sent_start:
                capmid[t.lower()] += 1
    return lower, capmid


def selftest() -> int:
    low, capmid = build_case_stats(
        ["may i have some mayonnaise, march on and bill the customer, city hall downtown, "
         "the river is far, he said the report is late"] * 30
        + ["gellhorn opened the case and rutger laughed at the report"] * 30)
    sp = NameSpotter(use_ner=False, case_stats=low, cap_stats=capmid)
    print("[L5 meta]", sp.meta)
    for t in ["Hello there, how are you doing today?",
              "Michael, we have to leave the city tonight.",
              "Mr. Daniels said the deal is off.",
              "Meet me in Liberty City at noon.",
              "You can call me later, okay?",
              "I saw him there last March, and he paid the bill.",
              "We are heading to Vespucci Beach after work."]:
        r = sp.rules_only_check(t)
        s, w = r.kinds(sp.strong_kinds, sp.weak_kinds)
        print(f"  strong={','.join(s) or '-':16} weak={','.join(w) or '-':10} ent={r.all_entities[:3]}  << {t[:34]}")
    return 0


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    sys.exit(selftest() if what == "selftest" else print("[L5 meta]", NameSpotter().meta) or 0)
