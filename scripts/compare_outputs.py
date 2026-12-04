"""两份清洗产出的客观对比(可追溯性 / 残留风险 / 语料损失)。

只打印数字和标签名, 不打印任何语料原文。

用法:
  python scripts/compare_outputs.py -i <原始语料> --a <产出A> --b <产出B>
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT_DIR, load_config, read_lines, win_ascii  # noqa: E402
from run_filter import read_cache  # noqa: E402
from rules import Lexicon  # noqa: E402

ARTIFACTS = {
    "bullet": re.compile(r"^\s*[-*•]\s"),
    "numbered": re.compile(r"^\s*\d+[.)]\s"),
    "quote_wrap": re.compile(r'^\s*[""].*[""]\s*$'),
    "md_bold": re.compile(r"\*\*|__"),
    "smart_punct": re.compile("[‘’“”—…]"),
    "cjk": re.compile("[一-鿿]"),
    "html": re.compile(r"&[a-z]+;|<[^>]{1,40}>"),
}


def load(path: Path) -> list[str]:
    return [t.strip() for _ln, t in read_lines(path) if t.strip()]


def main() -> int:
    win_ascii()
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    args = ap.parse_args()

    cfg = load_config()
    lex = Lexicon(substring_min_len=int(cfg["rules"]["substring_min_len"]))
    src = load(Path(args.input))
    srcset = set(src)
    idx = {t: ln for ln, t in read_lines(Path(args.input))}
    cache = read_cache(OUT_DIR / f"{Path(args.input).stem}.scores.tsv")
    guard = {}
    gp = OUT_DIR / f"{Path(args.input).stem}.guard.tsv"
    if gp.exists():
        for raw in open(gp, encoding="utf-8"):
            p = raw.rstrip("\n").split("\t")
            if p and p[0].isdigit():
                guard[int(p[0])] = p[1] if len(p) > 1 else ""

    print(f"[src] rows={len(src)} unique={len(srcset)}")

    outs = {}
    for lab, path in ((args.label_a, Path(args.a)), (args.label_b, Path(args.b))):
        rows = load(path)
        seen, dupes = set(), 0
        for t in rows:
            k = t.lower()
            dupes += k in seen
            seen.add(k)
        not_in_src = [t for t in rows if t not in srcset]
        art = Counter()
        for t in not_in_src:
            for name, rx in ARTIFACTS.items():
                if rx.search(t):
                    art[name] += 1
        words = sum(len(t.split()) for t in rows)
        lens = Counter(len(t.split()) for t in rows)
        short = sum(v for k, v in lens.items() if k <= 2)
        long_ = sum(v for k, v in lens.items() if k >= 25)
        outs[lab] = rows
        print(f"\n[{lab}] {path.name}")
        print(f"  rows={len(rows)}  unique={len(seen)}  dupes={dupes}")
        print(f"  在原始语料里找不到的行={len(not_in_src)} ({len(not_in_src)/max(len(rows),1):.2%})"
              f"  其中含 LLM 痕迹(项目符号/序号/引号包裹/markdown/中日韩/HTML)={dict(art)}")
        print(f"  词数={words} 平均句长={words/max(len(rows),1):.1f}  <=2词={short}  >=25词={long_}")

    a, b = set(x.lower() for x in outs[args.label_a]), set(x.lower() for x in outs[args.label_b])
    both, only_a, only_b = a & b, a - b, b - a
    print(f"\n[重叠] A∩B={len(both)}  仅A={len(only_a)}  仅B={len(only_b)}")

    def risk(rows, label, note):
        """对某一批行统计: L1 命中 / L2 超阈值 / L3 判 unsafe 或 controversial"""
        l1 = 0
        l2 = 0
        g = Counter()
        l1cats = Counter()
        peak = Counter()
        for t in rows:
            ln = idx.get(t)
            if ln is None:
                continue
            if lex.check(t).hit:
                l1 += 1
                l1cats.update(lex.check(t).cats)
            if ln in cache:
                probs = cache[ln][0]
                if probs and any(p >= cfg["labels"][k]["reject"] for k, p in probs.items()):
                    l2 += 1
                if probs:
                    k = max(probs, key=probs.get)
                    if probs[k] >= cfg["labels"][k].get("gray", 0):
                        peak[k] += 1
            if ln in guard:
                g[guard[ln] or "unparsed"] += 1
        m = max(len(rows), 1)
        print(f"\n[{label}] {note}: 行数={len(rows)}")
        print(f"  L1 词表命中={l1} ({l1/m:.2%})  {dict(l1cats)}")
        print(f"  L2 超 reject 阈值={l2} ({l2/m:.2%})  灰区峰值标签Top={dict(peak.most_common(5))}")
        print(f"  L3 结论分布={dict(g)}")
        return {"l1": l1, "l2": l2, "guard": dict(g), "n": len(rows)}

    only_a_rows = [t for t in outs[args.label_a] if t.lower() in only_a]
    only_b_rows = [t for t in outs[args.label_b] if t.lower() in only_b]
    ra = risk(only_a_rows, args.label_a, "仅 A 保留(=A 多留的)")
    rb = risk(only_b_rows, args.label_b, "仅 B 保留(=B 多留的)")

    # 双方都保留的行里, B 的残留风险(A 已经删了的风险行不可能在交集, 交集只用于对照基线)
    both_rows = [t for t in outs[args.label_a] if t.lower() in both]
    risk(both_rows, "交集", "A/B 共同保留")
    print(f"\n[对照] 仅A 风险行占比 l1={ra['l1']/max(ra['n'],1):.2%} l2={ra['l2']/max(ra['n'],1):.2%}"
          f"   仅B l1={rb['l1']/max(rb['n'],1):.2%} l2={rb['l2']/max(rb['n'],1):.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
