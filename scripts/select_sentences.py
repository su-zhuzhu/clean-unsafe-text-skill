"""精选层: 从 clean.txt(已分级)中挑出少量代表性句子(默认 ~2000)。

策略(与用户确认, 含 2026-12-04 手动修剪学习): 词汇覆盖最大化 + 强制结构多样化
+ 排除 suspect 存疑行 + 排除生词>5 的极端行 + 每级 1-2 词短句最多占 --max-short-ratio。
  默认参数取自用户 2026-12-04 手动修剪结果的回归分析, 可再用 --max-unknown / --max-short-ratio 微调。
- 分级预算: A1 20% / A2 20% / B1 25% / B2 25% / C1+C2 共 30% (按权重归一到 --total),
  池不足/短句受限时按比例回填给其余级别。
- fallback(同骨架配额补位)默认禁用: 宁可报缺口, 不填相似模板行; --allow-fallback 恢复。
- 行过滤: [laughs]/(gasps)/*sighs* 语气标签剔除(--keep-tagged);
  含省略号或首字母小写的疑似不完整句移入 <stem>.fragments.tsv 人工确认(--allow-fragments 进池)。
- 结构骨架: 实词归一为 *, 函数词保留类别(P/D/W/C/M/!/介词字面/数字#),
  相似度 = 骨架 2/3-gram 的 Jaccard。骨架只含类别标签与函数词, 可安全落盘。
- 确定性: 平手用 blake2b(seed, line_no); 与语料无关, 任何 clean.txt 同法处理。

stdout 只出现数字/标签/文件名, 绝不打印语料原文(内容安全约定)。

用法:
  python scripts/select_sentences.py -i out/xxx.clean.txt [--dry-run]
  python scripts/select_sentences.py -i ... --total 1000 --alloc "A1=300,A2=300,B1=400,B2=400,C=200"
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import OUT_DIR, REPORTS_DIR, json_dump, load_config, read_lines, win_ascii  # noqa: E402
from grade_level import (BE, HAVE, MODAL, IRREGULARS, LEVELS, LVL, WORD_RE,  # noqa: E402
                         load_cefr)

SKILL_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- 骨架化

PRON = {"i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your", "yours",
        "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them",
        "their", "theirs", "someone", "somebody", "anyone", "anybody", "everyone",
        "everybody", "noone", "nobody", "something", "anything", "everything"}
DET = {"a", "an", "the", "every", "each", "this", "these", "those", "all", "any",
       "no", "some", "both", "many", "much", "more", "most", "less", "least",
       "other", "another", "such", "enough"}
WH = {"what", "when", "where", "why", "who", "whom", "whose", "which", "how"}
CONJ = {"that", "if", "whether", "and", "but", "or", "so", "nor", "yet",
        "because", "although", "though", "while", "whereas", "unless", "until",
        "since", "before", "after", "once", "wherever"}
NEG = {"not", "n't", "no"}
LIT_PREP = {"to", "of", "in", "on", "at", "for", "with", "from", "by", "about",
            "up", "out", "off", "there", "here", "as", "than", "into", "onto",
            "over", "under", "vs"}
INTERJ = {"oh", "hey", "hi", "hello", "ok", "okay", "yeah", "yep", "nah", "uh",
          "uhh", "um", "wow", "well", "hmm", "huh", "oops", "ah", "aye", "yes"}
AUX = set(BE) | set(HAVE) | set(MODAL) | {"do", "does", "did", "done"} | set(NEG)
# 常见缩写整体归 M, 避免 don't / it's 被当实词
CONTR = {k for k in IRREGULARS if "'" in k} | {
    "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't", "can't", "cannot", "won't", "wouldn't",
    "couldn't", "shouldn't", "ain't", "it's", "i'm", "i've", "i'd", "i'll",
    "you're", "you've", "you'll", "you'd", "we're", "we've", "we'll",
    "they're", "they've", "they'll", "he's", "she's", "that's", "there's",
    "what's", "let's", "gonna", "gotta", "wanna"}
NUM_RE = re.compile(r"^\d+(\.\d+)?(%|st|nd|rd|th)?$")
# 语气/舞台标签: [laughs] (gasps) *sighs* ♪ —— 精选一律剔除(用户 2026-12-04 反馈)
TAG_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]+\*|♪|♫")
ELL_RE = re.compile(r"\.\.\.|…")


def first_alpha_lower(s: str) -> bool:
    for ch in s:
        if ch.isalpha():
            return ch.islower()
    return False


def classify_token(t: str) -> str:
    if NUM_RE.match(t):
        return "#"
    if t in CONTR:
        return "M"
    if t in WH:
        return "W"
    if t in CONJ:
        return "C"
    if t in AUX:
        return "M"
    if t in PRON:
        return "P"
    if t in DET:
        return "D"
    if t in INTERJ:
        return "!"
    if t in LIT_PREP:
        return t          # 介词/方位保留字面, 骨架信息量更高
    return "*"


def skeleton_of(line: str) -> str:
    """函数词骨架; 实词折叠为 */*2/*3。输出不含语料实词, 可安全落盘。"""
    toks = [m.group(0).lower() for m in WORD_RE.finditer(common.norm_unicode(line))]
    cls = [classify_token(t) for t in toks]
    out: list[str] = []
    star = 0
    for c in cls + ["#END"]:
        if c == "*":
            star += 1
            continue
        if star:
            out.append("*" if star == 1 else ("*2" if star == 2 else "*3"))
            star = 0
        if c != "#END":
            out.append(c)
    return " ".join(out)


def shingles_of(skel: str) -> set[str]:
    parts = skel.split()
    marked = ["^"] + parts + ["$"]
    out: set[str] = set()
    for i in range(len(marked) - 1):
        out.add(" ".join(marked[i:i + 2]))
    for i in range(len(marked) - 2):
        out.add(" ".join(marked[i:i + 3]))
    return out


# ---------------------------------------------------------------- 权重

LEVEL_MULT = (1.00, 0.80, 0.55, 0.35)          # diff = bucket_idx - word_idx, clamp>=3
UNKNOWN_MULT = {"a1": 0.20, "a2": 0.20, "b1": 0.20, "b2": 0.30, "c1": 0.45, "c2": 0.70}


def build_weights(df: Counter, n_lines: int, table: dict[str, str]) -> dict[str, tuple[float, ...]]:
    """word -> 6 个浮点(按 a1..c2 桶的权重)。"""
    logn = math.log(n_lines + 1)
    w: dict[str, tuple[float, ...]] = {}
    for x, d in df.items():
        idf = (math.log((n_lines + 1) / (1 + d)) / logn) ** 0.7
        base = 0.2 + 0.8 * idf
        lv = table.get(x)
        if lv:
            wi = LVL[lv]
            w[x] = tuple(base * LEVEL_MULT[min(max(LVL[L] - wi, 0), 3)] for L in LEVELS)
        else:
            w[x] = tuple(base * UNKNOWN_MULT[L] for L in LEVELS)
    return w


def tie_key(seed: int, line_no: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{line_no}".encode(), digest_size=8).digest(), "big")


# ---------------------------------------------------------------- 配额

ALLOC_DEFAULT = "A1=20%,A2=20%,B1=25%,B2=25%,C=30%"


def parse_alloc(s: str, total: int) -> dict[str, int]:
    """'A1=20%,...,C=30%' -> {a1:n,...}; C 均分给 c1/c2, 除非两者单独给出。"""
    out: dict[str, int] = {}
    c_share = None
    for part in s.split(","):
        k, _, v = part.partition("=")
        k_up, v = k.strip().upper(), v.strip()
        if not k_up or not v:
            raise SystemExit(f"[err] --alloc 解析失败: {part!r}")
        if v.endswith("%"):
            n = int(round(total * float(v[:-1]) / 100.0))
        else:
            n = int(v)
        if k_up == "C":
            c_share = n
            out.setdefault("c1", 0)
            out.setdefault("c2", 0)
        elif k_up.lower() in LVL:
            out[k_up.lower()] = n
        else:
            raise SystemExit(f"[err] --alloc 未知级别: {k_up}")
    if c_share is not None:
        if out.get("c1", 0) == 0 and out.get("c2", 0) == 0:
            out["c1"], out["c2"] = c_share // 2, c_share - c_share // 2
    for lv in LEVELS:
        out.setdefault(lv, 0)
    # 百分比按权重处理: 总和 != 100% 时归一化缩放到 total(最大余数法)
    s = sum(out.values())
    if s != total and s > 0:
        raw = {lv: out[lv] * total / s for lv in LEVELS}
        base = {lv: int(raw[lv]) for lv in LEVELS}
        rem = total - sum(base.values())
        for lv in sorted(LEVELS, key=lambda x: -(raw[x] - base[x]))[:rem]:
            base[lv] += 1
        out = base
    return out


def rebalance(targets: dict[str, int], pools: dict[str, int], total: int,
              ratios: dict[str, float]) -> dict[str, int]:
    """池不足的配额按原始比例回填给其余级别。"""
    t = dict(targets)
    for _ in range(len(LEVELS) + 1):
        capped = {lv: min(t[lv], pools[lv]) for lv in LEVELS}
        gap = total - sum(capped.values())
        if gap <= 0:
            return capped
        open_lv = [lv for lv in LEVELS if capped[lv] < pools[lv] and ratios.get(lv, 0) > 0]
        if not open_lv:
            return capped
        s = sum(ratios[lv] for lv in open_lv)
        add = {lv: int(gap * ratios[lv] / s) for lv in open_lv}
        rem = gap - sum(add.values())
        for lv in sorted(open_lv, key=lambda x: -ratios[x])[:rem]:
            add[lv] += 1
        for lv in open_lv:
            t[lv] = capped[lv] + add[lv]
    return {lv: min(t[lv], pools[lv]) for lv in LEVELS}


# ---------------------------------------------------------------- 选择引擎

class Pool:
    __slots__ = ("pos", "line_no", "toks", "text", "skel", "shs", "nsh",
                 "n_words", "n_unknown", "u", "gain")


def build_pool(entries, weights, covered, level, shingle_ids):
    pool = []
    for pos, (line_no, text, n_words, n_unknown) in enumerate(entries):
        toks = {m.group(0) for m in WORD_RE.finditer(common.norm_unicode(text))}
        p = Pool()
        p.pos, p.line_no, p.toks, p.text = pos, line_no, toks, text
        p.n_words, p.n_unknown = n_words, n_unknown
        p.skel = skeleton_of(text)
        shs = []
        for sh in shingles_of(p.skel):
            sid = shingle_ids.setdefault(sh, len(shingle_ids))
            shs.append(sid)
        p.shs = shs
        p.nsh = len(shs)
        p.u = tie_key(0, line_no)
        p.gain = sum(weights.get(x, (0.2,) * 6)[LVL[level]] for x in sorted(toks) if x not in covered)
        pool.append(p)
    return pool


class SimGate:
    """位图 Jaccard + 同骨架族配额。"""

    def __init__(self):
        self.bits: list[tuple[int, int]] = []   # (mask, n_shingles)
        self.fam: Counter[str] = Counter()

    def test(self, p: Pool, theta: float, quota: int) -> tuple[bool, float]:
        m = 0
        for sid in p.shs:
            m |= 1 << sid
        best = 0.0
        for (sm, sn) in self.bits:
            inter = (m & sm).bit_count()
            if not inter:
                continue
            j = inter / (p.nsh + sn - inter)
            if j > best:
                best = j
                if best >= theta:
                    return False, best
        if best >= theta or self.fam[p.skel] >= quota:
            return False, best
        return True, best

    def add(self, p: Pool) -> None:
        m = 0
        for sid in p.shs:
            m |= 1 << sid
        self.bits.append((m, p.nsh))
        self.fam[p.skel] += 1


def fresh_gain(p: Pool, weights, covered, lidx) -> float:
    # 按 sorted 顺序累加: set 迭代顺序受 str hash 随机化影响, 浮点求和顺序必须固定
    return sum(weights.get(x, (0.2,) * 6)[lidx] for x in sorted(p.toks) if x not in covered)


def select_level(pool, level, target, weights, covered, seed,
                 theta, relax_theta, quota, short_cap, allow_fallback):
    import heapq
    lidx = LVL[level]
    for p in pool:
        p.u = tie_key(seed, p.line_no)
    heap = [(-p.gain, p.n_unknown, p.u, p.pos) for p in pool]
    heapq.heapify(heap)
    gate = SimGate()
    by_pos = {p.pos: p for p in pool}
    accepted: list[tuple[Pool, float, float, str]] = []
    deferred: list[tuple[float, Pool, float]] = []
    n_short = 0
    n_short_capped = 0

    def short_blocked(p: Pool) -> bool:
        nonlocal n_short_capped
        if p.n_words > 2 or n_short < short_cap:
            return False
        n_short_capped += 1
        return True

    # 1) strict
    while heap and len(accepted) < target:
        neg, nu, u, pos = heapq.heappop(heap)
        p = by_pos[pos]
        if short_blocked(p):
            continue
        g = fresh_gain(p, weights, covered, lidx)
        if g < -neg - 1e-9:
            p.gain = g
            heapq.heappush(heap, (-g, nu, u, pos))
            continue
        ok, sim = gate.test(p, theta, quota)
        if not ok:
            deferred.append((-g, p, sim))
            continue
        accepted.append((p, g, sim, "strict"))
        gate.add(p)
        covered |= p.toks
        n_short += p.n_words <= 2

    # 2) relaxed(θ+ , quota×2), 按收益降序扫 deferred
    if len(accepted) < target and deferred:
        deferred.sort(key=lambda x: (-x[0], x[1].n_unknown, x[1].u, x[1].line_no))
        for _g, p, _sim in deferred:
            if len(accepted) >= target:
                break
            if short_blocked(p):
                continue
            g = fresh_gain(p, weights, covered, lidx)
            ok, sim = gate.test(p, relax_theta, quota * 2)
            if not ok:
                continue
            accepted.append((p, g, sim, f"relaxed(theta={relax_theta})"))
            gate.add(p)
            covered |= p.toks
        deferred = [x for x in deferred if x[1].pos not in {p.pos for p, *_ in accepted}]

    # 3) fallback(默认禁用: 用户会删掉这类补位行; --allow-fallback 恢复)
    if allow_fallback and len(accepted) < target and deferred:
        acc_pos = {p.pos for p, *_ in accepted}
        rest = [(fresh_gain(p, weights, covered, lidx), p) for _g, p, _s in deferred if p.pos not in acc_pos]
        rest.sort(key=lambda x: (-x[0], x[1].n_unknown, x[1].u, x[1].line_no))
        for g, p in rest:
            if len(accepted) >= target:
                break
            if short_blocked(p) or gate.fam[p.skel] >= quota * 4:
                continue
            accepted.append((p, g, 1.0, "fallback(quota)"))
            gate.add(p)
            covered |= p.toks
    return accepted, gate, n_short_capped


def do_select(pool, level, target, weights, covered, seed, theta, relax_theta, quota,
              short_cap, allow_fallback):
    return select_level(pool, level, target, weights, covered, seed, theta, relax_theta,
                        quota, short_cap, allow_fallback)


# ---------------------------------------------------------------- 主流程

def load_grades(path: Path) -> dict[int, tuple[str, int, int]]:
    out: dict[int, tuple[str, int, int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        next(f, None)
        for raw in f:
            p = raw.rstrip("\n").split("\t")
            if len(p) < 5 or not p[0].isdigit():
                continue
            out[int(p[0])] = (p[1], int(p[2]), int(p[3]))
    return out


def load_suspect_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if not path or not path.exists():
        return keys
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            if raw.startswith("#"):
                continue
            p = raw.rstrip("\n").split("\t")
            if len(p) >= 14:
                keys.add(p[13].strip().lower().replace("\t", " "))
    return keys


def main() -> int:
    win_ascii()
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", default=None, help="out/<base>.clean.txt")
    ap.add_argument("--grades", default=None)
    ap.add_argument("--suspect", default=None)
    ap.add_argument("--keep-suspect", action="store_true")
    ap.add_argument("--cefr", default=str(SKILL_ROOT / "references" / "CEFR.csv"))
    ap.add_argument("--total", type=int, default=2000)
    ap.add_argument("--alloc", default=ALLOC_DEFAULT)
    ap.add_argument("--sim-threshold", type=float, default=0.60)
    ap.add_argument("--relax-threshold", type=float, default=0.85)
    ap.add_argument("--max-per-skeleton", type=int, default=3)
    ap.add_argument("--max-short-ratio", type=float, default=0.15,
                    help="每级内 1-2 词短句的最大占比(用户修剪学习 2026-12-04)")
    ap.add_argument("--max-unknown", type=int, default=5,
                    help="n_unknown 超过此值的行不进池; <0 关闭")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="启用同骨架配额补位档(默认禁用: 该档行用户删除率 67.6%)")
    ap.add_argument("--keep-tagged", action="store_true",
                    help="保留带 [laughs]/(gasps)/*sighs* 语气标签的行(默认剔除)")
    ap.add_argument("--allow-fragments", action="store_true",
                    help="小写开头或含省略号的行照常进池(默认移入 fragments 清单待人工判完整度)")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.input:
        print("[err] 需要 -i/--input (精选的 clean.txt)")
        return 1

    inp = Path(args.input)
    if not inp.exists():
        print(f"[err] 找不到输入: {inp}")
        return 1
    stem = inp.stem                       # 例如 xxx.clean
    base = stem[:-6] if stem.endswith(".clean") else stem

    grades_p = Path(args.grades) if args.grades else inp.parent / "graded" / stem / f"{stem}.grades.tsv"
    if not grades_p.exists():
        print(f"[err] 缺少 grades.tsv: {grades_p}\n      先跑: python scripts/grade_level.py -i {inp}")
        return 1
    grades = load_grades(grades_p)
    lines = [(ln, t) for ln, t in read_lines(inp) if t.strip()]
    if len(grades) != len(lines):
        print(f"[err] grades 行数 {len(grades)} != clean 非空行 {len(lines)}(陈旧?), 重跑 grade_level.py")
        return 1

    susp_p = Path(args.suspect) if args.suspect else OUT_DIR / f"{base}.suspect.tsv"
    susp = set() if args.keep_suspect else load_suspect_keys(susp_p)
    table = load_cefr(Path(args.cefr))

    # 池按级别分组(suspect 排除, 与 run_filter 去重键一致; 生词过多的行不进池;
    # 语气标签剔除; 小写开头/省略号行默认移入 fragments 待人工确认完整性)
    entries_by_level: dict[str, list] = defaultdict(list)
    fragments: list[tuple[int, str, str]] = []
    n_excl, n_unk_excl, n_tagged = 0, Counter(), 0
    for ln, text in lines:
        level, n_words, n_unknown = grades[ln]
        t = text.strip()
        if t.lower().replace("\t", " ") in susp:
            n_excl += 1
            continue
        if TAG_RE.search(t):
            n_tagged += 1
            if not args.keep_tagged:
                continue
        if not args.allow_fragments and (ELL_RE.search(t) or first_alpha_lower(t)):
            flag = ("ellipsis" if ELL_RE.search(t) else "") + \
                   ("+lowercase" if first_alpha_lower(t) else "") or "lowercase"
            fragments.append((ln, level, flag))
            continue
        if 0 <= args.max_unknown < n_unknown:
            n_unk_excl[level] += 1
            continue
        entries_by_level[level].append((ln, text, n_words, n_unknown))
    pools = {lv: len(entries_by_level[lv]) for lv in LEVELS}
    short_pool = {lv: sum(1 for _l, _t, w, _u in entries_by_level[lv] if w <= 2) for lv in LEVELS}
    print(f"[pool] total={len(lines)} suspect_excluded={n_excl} tagged_excluded={n_tagged} "
          f"fragments_held={len(fragments)} unknown_gt_{args.max_unknown}_excluded={sum(n_unk_excl.values())}")
    for lv in LEVELS:
        print(f"  {lv.upper()}: {pools[lv]:7d}  (1-2词: {short_pool[lv]})")

    # 目标配额: 归一化 + 短句限额(以初始目标为基数) + 池不足回填
    t0 = parse_alloc(args.alloc, args.total)
    ratios = {lv: t0[lv] or 1e-9 for lv in LEVELS}
    short_budget = {lv: min(short_pool[lv], math.ceil(t0[lv] * args.max_short_ratio))
                    for lv in LEVELS}
    caps = {lv: (pools[lv] - short_pool[lv]) + short_budget[lv] for lv in LEVELS}
    total_eff = min(args.total, sum(caps.values()))
    targets = rebalance(t0, caps, total_eff, ratios)
    short_cap = {lv: min(short_budget[lv], targets[lv]) for lv in LEVELS}
    print(f"[alloc] {args.alloc} total={args.total} -> " +
          " ".join(f"{lv.upper()}={targets[lv]}" for lv in LEVELS))

    if args.dry_run:
        for lv in LEVELS:
            fams = Counter(skeleton_of(t) for _ln, t, _w, _u in entries_by_level[lv])
            print(f"  [dry] {lv.upper()}: pool={pools[lv]} target={targets[lv]} "
                  f"short_cap={short_cap[lv]}/{short_pool[lv]} "
                  f"skeleton_families={len(fams)} largest_family={max(fams.values(), default=0)}")
        return 0

    t0 = time.time()
    df: Counter = Counter()
    for lv in LEVELS:
        for ln, text, _w, _u in entries_by_level[lv]:
            df.update({m.group(0) for m in WORD_RE.finditer(common.norm_unicode(text))})
    weights = build_weights(df, len(lines), table)
    print(f"[df] unique_words={len(df)} weights_built {time.time() - t0:.1f}s")

    outdir = Path(args.outdir) if args.outdir else OUT_DIR / "selected" / stem
    outdir.mkdir(parents=True, exist_ok=True)
    text_by_no = {ln: t for ln, t in lines}
    with open(outdir / f"{stem}.fragments.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("line_no\tlevel\tflag\ttext\n")
        for ln, lv, flag in fragments:
            f.write(f"{ln}\t{lv}\t{flag}\t{text_by_no[ln].strip()}\n")
    covered: set = set()
    shingle_ids: dict[str, int] = {}

    rows = []
    summary_levels = {}
    for lv in LEVELS:
        if targets[lv] <= 0 or not entries_by_level[lv]:
            summary_levels[lv] = {"pool": pools[lv], "target": 0, "actual": 0}
            continue
        pool = build_pool(entries_by_level[lv], weights, covered, lv, shingle_ids)
        acc, gate, n_short_capped = do_select(
            pool, lv, targets[lv], weights, covered, args.seed,
            args.sim_threshold, args.relax_threshold, args.max_per_skeleton,
            short_cap[lv], args.allow_fallback)
        acc_lines = sorted(acc, key=lambda x: x[0].line_no)
        with open(outdir / f"{stem}.{lv.upper()}.txt", "w", encoding="utf-8", newline="\n") as f:
            for p, *_ in acc_lines:
                f.write(p.text + "\n")
        for rank, (p, g, sim, note) in enumerate(acc, 1):   # rank = 选中顺序(收益贪心序)
            rows.append([p.line_no, lv, rank, p.n_words, p.n_unknown, len(p.toks),
                         f"{g:.4f}", f"{sim:.3f}", p.skel, note])
        fams = gate.fam
        n_short = sum(1 for p, *_ in acc if p.n_words <= 2)
        summary_levels[lv] = {
            "pool": pools[lv], "unknown_excluded": n_unk_excl[lv],
            "short_pool": short_pool[lv], "short_cap": short_cap[lv], "short_kept": n_short,
            "short_rejected_by_cap": n_short_capped,
            "target": targets[lv], "actual": len(acc), "shortfall": max(0, targets[lv] - len(acc)),
            "n_families": len(fams),
            "largest_family_share": round(max(fams.values(), default=0) / max(len(acc), 1), 4),
            "fallback_used": any(x[3].startswith("fallback") for x in acc),
            "relaxed_used": any(x[3].startswith("relaxed") for x in acc),
        }
        print(f"  [{lv.upper()}] target={targets[lv]} actual={len(acc)} short={n_short}/{short_cap[lv]} "
              f"families={len(fams)} ({time.time() - t0:.0f}s)")

    with open(outdir / f"{stem}.selected.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("line_no\tlevel\trank_selected\tn_words\tn_unknown\tn_tokens\t"
                "coverage_gain\tbest_sim\tskeleton\tnotes\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")

    cefr_cov = len(covered & table.keys())
    total_sel = sum(s["actual"] for s in summary_levels.values())
    summary = {
        "input": str(inp), "seed": args.seed, "total_selected": total_sel,
        "suspect_excluded": n_excl, "tagged_excluded": n_tagged, "fragments_held": len(fragments),
        "sim_threshold": args.sim_threshold, "relax_threshold": args.relax_threshold,
        "max_per_skeleton": args.max_per_skeleton, "alloc": targets,
        "max_short_ratio": args.max_short_ratio, "max_unknown": args.max_unknown,
        "allow_fallback": args.allow_fallback, "shortfall_total": max(0, args.total - total_sel),
        "levels": summary_levels,
        "unique_words_selected": len(covered),
        "corpus_words_total": len(df),
        "cefr_words_covered": cefr_cov,
        "cefr_coverage_pct": round(100.0 * cefr_cov / max(len(table), 1), 2),
        "seconds": round(time.time() - t0, 1),
    }
    json_dump(summary, REPORTS_DIR / f"{stem}.select_summary.json")
    print(f"[done] selected={total_sel} cefr_covered={cefr_cov}/{len(table)} "
          f"({summary['cefr_coverage_pct']}%) in {summary['seconds']}s")
    print(f"[out] {outdir}")
    print(f"[out] {outdir / (stem + '.selected.tsv')}")
    return 0


# ---------------------------------------------------------------- selftest

def selftest() -> int:
    ok, total = 0, 10

    def check(name: str, cond: bool) -> None:
        nonlocal ok
        ok += cond
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")

    s1 = skeleton_of("I like tea")
    s2 = skeleton_of("You hate coffee")
    check("skeleton equiv", s1 == s2)
    s3 = skeleton_of("You don't think he is going to make it")
    check("skeleton no content", "*" in s3 and "think" not in s3 and "going" not in s3)
    sh = shingles_of(s1)
    check("shingles overlap", len(sh & shingles_of(s2)) == len(sh))
    p = {"a1": 100, "a2": 100, "b1": 9697, "b2": 12707, "c1": 26428, "c2": 5233}
    tg = parse_alloc(ALLOC_DEFAULT, 2000)
    rt = {k: v or 1e-9 for k, v in tg.items()}
    rb = rebalance(tg, p, 2000, rt)
    check("rebalance sum", sum(rb.values()) == 2000)
    check("rebalance cap", rb["a1"] <= 100 and rb["b1"] >= tg["b1"])
    check("deterministic tie", tie_key(1, 5) == tie_key(1, 5) and tie_key(1, 5) != tie_key(2, 5))
    w = build_weights(Counter({"abc": 1, "the": 50}), 100, {})
    check("rarer word heavier", w["abc"][0] > w["the"][0])
    check("tag detect", bool(TAG_RE.search("Oh hey [laughs]")) and bool(TAG_RE.search("(gasps)"))
          and bool(TAG_RE.search("*sighs*")))
    check("ellipsis detect", bool(ELL_RE.search("wait... what")) and not ELL_RE.search("end."))
    check("lowercase start", first_alpha_lower("iPhone is great")
          and first_alpha_lower("'kay") and not first_alpha_lower("The ... x"))
    print(f"[selftest] {ok}/{total} passed")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
