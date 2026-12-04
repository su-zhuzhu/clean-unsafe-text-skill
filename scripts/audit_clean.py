"""对产出做反向自检: 把 clean.txt 再喂一遍各层, 统计"漏网"的行。

只打印计数和标签名, 不打印任何语料原文。

用法: python scripts/audit_clean.py [-i 原始语料] [--clean 产出文件] [--sample N]
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import OUT_DIR, REPORTS_DIR, load_config, read_lines, win_ascii  # noqa: E402
from langcheck import LangChecker  # noqa: E402
from names import NameSpotter, build_case_stats  # noqa: E402
from rules import Lexicon  # noqa: E402


def main() -> int:
    win_ascii()
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("--clean", default=None)
    ap.add_argument("--with-cache", action="store_true", help="用 scores.tsv 复查 L2/L5-NER 分数")
    args = ap.parse_args()

    cfg = load_config()
    src = Path(args.input)
    clean = Path(args.clean) if args.clean else OUT_DIR / f"{src.stem}.clean.txt"
    if not clean.exists():
        print(f"[err] 没有 {clean}")
        return 1

    lex = Lexicon(substring_min_len=int(cfg["rules"]["substring_min_len"]))
    lang = LangChecker(cfg)
    low, capmid = build_case_stats((t for _, t in read_lines(src)))
    sp = NameSpotter(cfg, use_ner=False, case_stats=low, cap_stats=capmid)

    n = 0
    l1_hits: Counter[str] = Counter()
    lang_hits: Counter[str] = Counter()
    name_hits: Counter[str] = Counter()
    dupes = 0
    seen: set[str] = set()

    cache = {}
    if args.with_cache:
        from run_filter import read_cache
        cache = read_cache(OUT_DIR / f"{src.stem}.scores.tsv")

    idx = {t.strip(): ln for ln, t in read_lines(src)}
    guard = {}
    gp = OUT_DIR / f"{src.stem}.guard.tsv"
    if gp.exists():
        for raw in open(gp, encoding="utf-8"):
            p = raw.rstrip("\n").split("\t")
            if p and p[0].isdigit():
                guard[int(p[0])] = p[1] if len(p) > 1 else ""
    guard_cleared = 0

    for _ln, line in read_lines(clean):
        if not line.strip():
            continue
        n += 1
        r1 = lex.check(line)
        if r1.hit:
            # 冲突行被 L3 判 safe 捞回是设计行为, 不算漏网
            ln = idx.get(line.strip())
            if ln is not None and guard.get(ln) == "safe":
                guard_cleared += 1
            else:
                l1_hits.update(r1.cats)
        rl = lang.check(line)
        strong = set(cfg["language"]["strong_flags"]) & set(rl.flags)
        if strong:
            lang_hits.update(strong)
        s, _w = sp.rules_only_check(line).kinds(set(cfg["names"]["strong"]), set())
        if s:
            name_hits.update(s)
        k = line.strip().lower()
        dupes += k in seen
        seen.add(k)

    print(f"[audit] clean 行数 {n}  原始 {sum(1 for _ in read_lines(src))}  唯一 {len(seen)}  重复 {dupes}")
    print(f"[audit] L1 漏网   {sum(l1_hits.values())} 行次  {dict(l1_hits)}   "
          f"(另有 {guard_cleared} 行是 L3 判 safe 主动捞回的, 不计漏网)")
    print(f"[audit] L4 漏网   {sum(lang_hits.values())} 行次  {dict(lang_hits)}")
    print(f"[audit] L5 漏网   {sum(name_hits.values())} 行次  {dict(name_hits)}")

    if args.with_cache and cache:
        bad = 0
        for _ln, line in read_lines(clean):
            ln = idx.get(line.strip())
            if ln is None or ln not in cache:
                continue
            probs = cache[ln][0]
            if any(p >= cfg["labels"][lab]["reject"] for lab, p in probs.items()):
                bad += 1
        print(f"[audit] L2 漏网(超阈值仍在 clean) {bad} 行")

    out = REPORTS_DIR / f"{src.stem}.audit.json"
    common.json_dump({
        "clean": str(clean), "rows": n, "unique": len(seen), "dupes": dupes,
        "l1_leak": dict(l1_hits), "l4_leak": dict(lang_hits), "l5_leak": dict(name_hits),
        "l3_recovered_kept": guard_cleared, "guard_rows": len(guard),
        "thresholds": {"labels": cfg["labels"], "language": cfg["language"], "names": cfg["names"]},
    }, out)
    print(f"[report] {out.relative_to(common.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
