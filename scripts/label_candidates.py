"""用本机 ollama 上的通用模型给"专名候选"打标签: person / place / business / other。

设计原则: 不要让通用对话模型去读整段露骨语料, 这里只喂给它
候选词本身(几十个词, 一句话上下文都没有), 既不会触发任何云端风控, 也快得很。

输入: reports/<stem>.name_candidates.tsv (discover 生成)
输出:
  reports/<stem>.name_candidates.labeled.tsv   候选 -> 标签, 供你人工过一遍
  config/wordlists/names.auto.txt              person 类
  config/wordlists/places.auto.txt             place/business 类
两个 .auto.txt 会被 names.py 自动并入名单(与手工名单分开存, 方便你删掉不想要的)。

用法:
  python scripts/label_candidates.py -i input.txt [--model qwen3.5:9b] [--top 300]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (OUT_DIR, REPORTS_DIR, WORDLIST_DIR, load_config, win_ascii)  # noqa: E402

KIND_LABELS = ("person", "place", "business", "other")
SYSTEM = (
    "You classify proper-noun candidates mined from an English video-game dialogue corpus.\n"
    "The input is a numbered list, one candidate per line, like:\n"
    "0: some phrase\n1: another phrase\n"
    "Answer with one line per input, numbered identically, like:\n"
    "0: person\n1: place\n"
    "Labels: person = a character name (given name, surname, or full name, optionally with a title). "
    "place = city, district, street, landmark, building, region. "
    "business = shop, brand, company, gang, radio station. "
    "other = ordinary English word, slang, or a fragment wrongly split out of a sentence.\n"
    "Do not explain. Do not reorder or skip numbers."
)
LABEL_RE = re.compile(r"\b(person|places?|business(?:es)?|companies|company|other|place|person)\b", re.I)
LINE_RE = re.compile(r"^\s*[\(【]?\s*(\d{1,4})\s*[\)】:.、\-]?\s*(.+)$")
NORM = {"persons": "person", "people": "person", "places": "place", "businesses": "business",
        "company": "business", "companies": "business"}


def parse_labels(text: str, n: int) -> list[str | None]:
    """两种风格都吃: 带编号的回填, 不守编号的按出现顺序回填。"""
    by_idx: dict[int, str] = {}
    seq: list[str] = []
    for line in text.splitlines():
        s = line.strip(" -*\t`")
        if not s:
            continue
        m = LINE_RE.match(s)
        idx, rest = (int(m.group(1)), m.group(2)) if m else (None, s)
        hits = []
        for mo in LABEL_RE.finditer(rest):            # 一行里可能塞了多个标签
            lab = mo.group(1).lower()
            lab = NORM.get(lab, lab.rstrip("s") if lab.endswith("s") else lab)
            if lab in KIND_LABELS:
                hits.append(lab)
        if not hits:
            continue
        seq.extend(hits)
        if idx is not None and idx < n:
            by_idx.setdefault(idx, hits[0])
    if len(by_idx) >= max(1, int(n * 0.6)):
        return [by_idx.get(i) for i in range(n)]
    return (seq[:n] + [None] * n)[:n]


class LLM:
    def __init__(self, host: str, model: str, timeout: int = 900, think: bool = False):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.think = think
        self.calls = 0
        self.secs = 0.0
        self.empty = 0

    def chat(self, system: str, user: str) -> str:
        payload = {"model": self.model, "stream": False,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   "options": {"temperature": 0.0, "top_p": 1.0, "num_predict": 1024, "seed": 7}}
        # qwen3.5 这类 thinking 模型默认把整段推理塞进 message.thinking, content 会空掉;
        # 标注任务不需要思考链, think=false 直接要答案。
        if not self.think:
            payload["think"] = False
        t0 = time.time()
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        self.calls += 1
        self.secs += time.time() - t0
        m = d.get("message") or {}
        out = m.get("content") or d.get("response") or ""
        if not out.strip():
            self.empty += 1
            if self.empty <= 2:
                print(f"  [warn] content 为空(thinking 长度 {len(m.get('thinking') or '')}), "
                      f"done_reason={d.get('done_reason')} -> 试加 --think 或调大 --batch")
        return out

    def ensure(self) -> None:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
        base = self.model.split(":")[0]
        if base not in out:
            raise SystemExit(f"ollama 没有 {self.model}; 现有:\n{out}")


def load_candidates(cand: Path, top: int) -> list[tuple[str, str, int]]:
    """两类候选各取前 top 条(只按文件顺序截会全落在短语上, 单词候选一条都标不到)。"""
    if not cand.exists():
        raise SystemExit(f"找不到 {cand}; 先跑 run_filter.py discover")
    per: dict[str, list[tuple[str, str, int]]] = {"phrase": [], "uncommon": []}
    with open(cand, "r", encoding="utf-8") as f:
        for raw in f:
            if raw.startswith("#") or not raw.strip():
                continue
            p = raw.rstrip("\n").split("\t")
            if len(p) < 3 or not p[2].isdigit():
                continue
            if p[0] in per:
                per[p[0]].append((p[0], p[1], int(p[2])))
    rows = per["phrase"][:top] + per["uncommon"][:top]
    rows.sort(key=lambda x: -x[2])
    return rows


def batch_label(llm: LLM, items: list[tuple[str, str, int]], sizes: list[int],
                done: set[str]) -> dict[str, str]:
    """分批标注; 上一轮没解析出来的条目用更小的批再试一轮(小模型偶尔会跑偏)。"""
    out: dict[str, str] = {}
    pending = [x for x in items if x[1] not in done]
    for bs in sizes:
        if not pending:
            break
        got_this = 0
        for i in range(0, len(pending), bs):
            chunk = pending[i:i + bs]
            ref = [s for _k, s, _c in chunk]
            # 只喂编号 + 候选词本身, 不喂任何整句
            user = "\n".join(f"{j}: {s}" for j, s in enumerate(ref))
            text = llm.chat(SYSTEM, user)
            labs = parse_labels(text, len(ref))
            for s, lab in zip(ref, labs):
                if lab:
                    out[s] = lab
                    got_this += 1
            if not any(labs):
                print(f"    [warn] {bs} 条整批未解析: {text[:60]!r}")
            if (i // bs) % 10 == 9:
                print(f"  batch={bs} {min(i + bs, len(pending))}/{len(pending)}  "
                      f"({llm.secs / max(llm.calls, 1):.1f}s/批)")
        pending = [x for x in pending if x[1] not in out]
        print(f"[round] batch={bs}: 本轮新标 {got_this}, 仍缺 {len(pending)}")
    return out


def main() -> int:
    win_ascii()
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("--model", default=None, help="默认取 thresholds.json 里 guard.model 之外的通用模型")
    ap.add_argument("--top", type=int, default=400)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--host", default=None)
    ap.add_argument("--think", action="store_true", help="允许模型先思考(thinking 模型下 content 容易空)")
    args = ap.parse_args()

    cfg = load_config()
    host = args.host or cfg["guard"]["host"]
    model = args.model or "qwen3.5:9b"
    stem = Path(args.input).stem
    cand = REPORTS_DIR / f"{stem}.name_candidates.tsv"
    items = load_candidates(cand, args.top)
    print(f"[in] {cand.name}: {len(items)} 候选  model={model}")

    out_tsv = REPORTS_DIR / f"{stem}.name_candidates.labeled.tsv"
    done: set[str] = set()
    prev: dict[str, str] = {}
    if out_tsv.exists():
        with open(out_tsv, "r", encoding="utf-8") as f:
            for raw in f:
                p = raw.rstrip("\n").split("\t")
                if len(p) >= 2 and not raw.startswith("#") and p[1] not in ("unlabeled", "error"):
                    prev[p[0]] = p[1]
        done = set(prev)
        print(f"[resume] 已标注 {len(done)}")

    llm = LLM(host, model, think=args.think)
    llm.ensure()
    got = batch_label(llm, items, [args.batch, 4, 1], done)
    merged = {**{s: l for s, l in prev.items()}, **got}
    with open(out_tsv, "w", encoding="utf-8", newline="\n") as f:
        f.write("#surface\tlabel\tkind\tcount\n")
        for kind, surf, cnt in items:
            f.write(f"{surf}\t{merged.get(surf, 'unlabeled')}\t{kind}\t{cnt}\n")
    tally: dict[str, int] = {}
    for v in merged.values():
        tally[v] = tally.get(v, 0) + 1
    print(f"[out] {out_tsv.relative_to(out_tsv.parents[2])}  标签分布: {tally}")

    names = sorted(s for s, l in merged.items() if l == "person")
    places = sorted(s for s, l in merged.items() if l in {"place", "business"})
    (WORDLIST_DIR / "names.auto.txt").write_text(
        "# auto: label_candidates.py 判为 person, 请复核后删掉误判\n" + "\n".join(names) + "\n",
        encoding="utf-8", newline="\n")
    (WORDLIST_DIR / "places.auto.txt").write_text(
        "# auto: label_candidates.py 判为 place/business, 请复核\n" + "\n".join(places) + "\n",
        encoding="utf-8", newline="\n")
    print(f"[lists] names.auto.txt {len(names)} / places.auto.txt {len(places)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
