"""L6 之后的难度分级: 按 references/level.md 把 clean.txt 拆成 A1/A2/B1/B2/C1/C2。

判据三取其一取最大: 句长上限 + 词表 CEFR 等级(CEFR.csv) + 语法信号(从句/被动/非谓语...)。
这是启发式分级, 不追求 100% 准确; 报告里给出每句的判据, 可抽查。

stdout 只有数字与文件名, 不打印任何语料原文(与整条管线的内容安全约定一致)。

用法:
  python scripts/grade_level.py -i out/xxx.clean.txt
  python scripts/grade_level.py -i out/xxx.clean.txt --csv references/CEFR.csv --outdir out/graded
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, REPORTS_DIR, json_dump, read_lines, win_ascii  # noqa: E402

SKILL_ROOT = HERE.parent
LEVELS = ["a1", "a2", "b1", "b2", "c1", "c2"]
LVL = {v: i for i, v in enumerate(LEVELS)}

# level.md 的句长上限: A1<=2, A2<=4, B1<=7, B2<=10, C1<=14, C2<=18
MAX_WORDS = {"a1": 2, "a2": 4, "b1": 7, "b2": 10, "c1": 14, "c2": 10**9}

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")

RELATIVIZER = {"who", "whom", "whose", "which"}          # that 需跟在名词/代词后, 单独判
SUBORD_BASIC = {"because", "when", "if", "after", "before", "until", "since", "as"}
SUBORD_HARD = {"although", "though", "while", "whereas", "unless", "once", "wherever"}
COORD = {"and", "but", "or", "so"}
PAST_PART_ICULARS = {
    "been", "done", "gone", "seen", "taken", "given", "made", "found", "brought",
    "thought", "kept", "felt", "left", "meant", "sent", "met", "built", "bought",
    "caught", "taught", "said", "held", "stolen", "written", "spoken", "broken",
    "chosen", "forgotten", "grown", "known", "ridden", "risen", "driven", "fallen",
    "sworn", "had", "sold", "told", "read", "put", "set", "cut", "let", "paid",
    "heard", "led", "lost", "meant", "shown", "sung", "sunk", "worn", "won",
}
BE = {"am", "is", "are", "was", "were", "be", "been", "being"}
HAVE = {"have", "has", "had"}
MODAL = {"might", "could", "would", "should", "must", "may", "will", "can"}
INV_ADX = {"never", "rarely", "seldom", "hardly", "scarcely", "no", "only", "not", "little"}


# 常用不规则/缩略形式: CEFR 表按原形收录, 这些高频变形需要手工回映射
IRREGULARS = {
    "am": "a1", "is": "a1", "are": "a1", "was": "a1", "were": "a1", "be": "a1",
    "been": "a1", "being": "a1", "do": "a1", "does": "a1", "did": "a1", "done": "a1",
    "said": "a1", "told": "a1", "went": "a1", "gone": "a1", "got": "a1", "gotten": "a2",
    "made": "a1", "came": "a1", "saw": "a1", "knew": "a1", "know": "a1", "think": "a1",
    "thought": "a1", "found": "a1", "gave": "a1", "taken": "a1", "took": "a1",
    "felt": "a1", "left": "a1", "kept": "a1", "met": "a1", "meant": "a1", "sent": "a1",
    "built": "a1", "bought": "a1", "caught": "a1", "taught": "a1", "held": "a1",
    "heard": "a1", "held": "a1", "let": "a1", "put": "a1", "set": "a1", "cut": "a1",
    "yes": "a1", "no": "a1", "not": "a1", "n't": "a1", "don": "a1", "doesn": "a1",
    "didn": "a1", "isn": "a1", "aren": "a1", "wasn": "a1", "weren": "a1", "can": "a1",
    "cannot": "a1", "ca": "a1", "wo": "a1", "won": "a1", "wouldn": "a1", "couldn": "a1",
    "shouldn": "a1", "it's": "a1", "i'm": "a1", "you're": "a1", "that's": "a1",
    "there's": "a1", "what's": "a1", "i'll": "a1", "i've": "a1", "i'd": "a1",
    "gonna": "b1", "gotta": "b1", "wanna": "b1", "kinda": "b1", "ok": "a1", "okay": "a1",
    "uh": "a1", "um": "a1", "hey": "a1", "hi": "a1", "hello": "a1", "yeah": "a1",
    "yep": "a1", "nah": "a1", "ain": "b1", "guy": "a1", "guys": "a1", "dude": "b1",
}


def stem_candidates(w: str) -> list[str]:
    """把屈折形式还原成若干候选原形, 逐个查 CEFR 表。"""
    out = [w]
    if "'" in w:                                  # don't -> don / t / not
        head, _, tail = w.partition("'")
        out.insert(0, head)
        out.append(tail)
        out.append("n't" if tail.startswith("n") else tail)
    for suf, back in (("ies", "y"),):
        if w.endswith(suf) and len(w) > 4:
            out.append(w[:-len(suf)] + back)
    for suf in ("es", "s", "ed", "ing", "ly", "er", "est"):
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            base = w[:-len(suf)]
            out.append(base)
            if suf in ("ing", "ed", "er", "est") and len(base) > 2 and base[-1] == base[-2]:
                out.append(base[:-1])          # running -> runni -> run? (再剥一层)
            if suf in ("ing", "ed", "er", "est"):
                out.append(base + "e")         # making -> make, dancing -> danc+e
    return out


def load_cefr(path: Path) -> dict[str, str]:
    table: dict[str, str] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            w = (row.get("Word") or "").strip().lower()
            lv = (row.get("CEFR") or "").strip().lower()
            if w and lv in LVL:
                table[w] = lv
    return table


def word_level(w: str, table: dict[str, str]) -> str | None:
    if w in IRREGULARS:
        return IRREGULARS[w]
    for cand in stem_candidates(w):
        if cand in table:
            return table[cand]
        if cand in IRREGULARS:
            return IRREGULARS[cand]
    return None


def classify(line: str, table: dict[str, str]) -> tuple[str, dict]:
    toks = [m.group(0).lower() for m in WORD_RE.finditer(line)]
    n = len(toks)
    if n == 0:
        return "a1", {"n": 0, "signals": ["empty"]}

    known: list[str] = []
    unknown = 0
    for t in toks:
        lv = word_level(t, table)
        if lv:
            known.append(lv)
        else:
            unknown += 1

    sig: list[str] = []
    gate_len = next(lv for lv in LEVELS if n <= MAX_WORDS[lv])
    if n > 18:
        sig.append(f"len>{18}")

    # 词表难度: 已知词的最高级; 未知词按数量升档
    gate_vocab = max((LVL[l] for l in known), default=0)
    if 1 <= unknown <= 3:
        gate_vocab = max(gate_vocab, LVL["c1"])
        sig.append(f"unknown={unknown}")
    elif unknown >= 4:
        gate_vocab = LVL["c2"]
        sig.append(f"unknown={unknown}")

    # 语法信号 -> 至少要求的等级
    gate_struct = 0
    tokset = set(toks)
    sents = re.sub(r"\s+", " ", line.lower())

    if tokset & COORD:
        gate_struct = max(gate_struct, LVL["b1"]); sig.append("coord")
    if re.search(r"\bto [a-z]", sents):
        gate_struct = max(gate_struct, LVL["b1"]); sig.append("to_inf")
    if any(t.endswith("ing") and t not in ("thing", "something", "nothing", "everything",
                                           "morning", "evening", "meeting", "building",
                                           "feeling", "living", "dining", "shopping",
                                           "swing", "king", "bring", "during", "string")
           for t in toks):
        gate_struct = max(gate_struct, LVL["b2"]); sig.append("-ing")

    rel = len(tokset & RELATIVIZER) + len(re.findall(r"\bthat\b", sents))
    if rel:
        gate_struct = max(gate_struct, LVL["b2"]); sig.append("rel")
    if tokset & SUBORD_BASIC:
        gate_struct = max(gate_struct, LVL["b2"]); sig.append("subord")
    is_passive = any(t in BE and i + 1 < n and
                     (toks[i + 1].endswith("ed") or toks[i + 1] in PAST_PART_ICULARS)
                     for i, t in enumerate(toks))
    if is_passive:
        gate_struct = max(gate_struct, LVL["b2"]); sig.append("passive")
    if any(t in HAVE and i + 1 < n and (toks[i + 1].endswith("ed") or toks[i + 1] in PAST_PART_ICULARS)
           for i, t in enumerate(toks)):
        gate_struct = max(gate_struct, LVL["b2"]); sig.append("perfect")

    if tokset & SUBORD_HARD:
        gate_struct = max(gate_struct, LVL["c1"]); sig.append("subord_hard")
    if "if" in tokset and "were" in tokset:
        gate_struct = max(gate_struct, LVL["c1"]); sig.append("subjunctive")
    if any(t in MODAL and i + 1 < n and toks[i + 1] == "have" for i, t in enumerate(toks)):
        gate_struct = max(gate_struct, LVL["c1"]); sig.append("modal_perfect")
    if re.search(r"\bhaving \w+(ed|en)\b", sents) or re.search(r"\bto be \w+(ed|en)\b", sents):
        gate_struct = max(gate_struct, LVL["c1"]); sig.append("nonfinite_complex")
    if rel and (tokset & (SUBORD_BASIC | SUBORD_HARD)):
        gate_struct = max(gate_struct, LVL["c2"]); sig.append("nested")
    first = toks[0] if toks else ""
    if first in INV_ADX and n > 1 and (toks[1] in BE or toks[1] in HAVE or toks[1] in MODAL
                                       or toks[1].endswith(("do", "did"))):
        gate_struct = max(gate_struct, LVL["c2"]); sig.append("inversion")

    final = LEVELS[max(LVL[gate_len], gate_vocab, gate_struct)]
    return final, {"n": n, "unknown": unknown, "signals": sig}


def main() -> int:
    win_ascii()
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True, help="通常是 out/<stem>.clean.txt")
    ap.add_argument("--csv", default=str(SKILL_ROOT / "references" / "CEFR.csv"))
    ap.add_argument("--outdir", default=None, help="默认 out/graded/<stem>/")
    args = ap.parse_args()

    table = load_cefr(Path(args.csv))
    if not table:
        print(f"[err] CEFR 表为空: {args.csv}")
        return 1
    print(f"[cefr] {len(table)} words loaded")

    src = Path(args.input)
    outdir = Path(args.outdir) if args.outdir else src.parent / "graded" / src.stem
    outdir.mkdir(parents=True, exist_ok=True)

    sinks = {lv: open(outdir / f"{src.stem}.{lv.upper()}.txt", "w", encoding="utf-8", newline="\n")
             for lv in LEVELS}
    grades = open(outdir / f"{src.stem}.grades.tsv", "w", encoding="utf-8", newline="\n")
    grades.write("line_no\tlevel\tn_words\tn_unknown\tsignals\n")

    cnt: Counter[str] = Counter()
    total = 0
    for ln, text in read_lines(src):
        if not text.strip():
            continue
        total += 1
        lv, info = classify(text, table)
        cnt[lv] += 1
        sinks[lv].write(text + "\n")
        grades.write(f"{ln}\t{lv}\t{info['n']}\t{info.get('unknown', 0)}\t{','.join(info['signals'])}\n")
    for s in sinks.values():
        s.close()
    grades.close()

    print(f"[done] {total} rows -> {outdir}")
    for lv in LEVELS:
        c = cnt[lv]
        print(f"  {lv.upper()}: {c:7d}  ({100.0 * c / max(total, 1):5.1f}%)")
    sig = Counter()
    with open(outdir / f"{src.stem}.grades.tsv", encoding="utf-8") as f:
        next(f)
        for raw in f:
            p = raw.rstrip("\n").split("\t")
            for s in (p[4].split(",") if len(p) > 4 and p[4] else []):
                sig[s] += 1
    rep = {"input": str(src), "total": total,
           "by_level": {lv: cnt[lv] for lv in LEVELS},
           "by_signal": dict(sig.most_common(30))}
    json_dump(rep, REPORTS_DIR / f"{src.stem}.grade_summary.json")
    print(f"[report] {REPORTS_DIR / (src.stem + '.grade_summary.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
