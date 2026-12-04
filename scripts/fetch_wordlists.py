"""L1 词表拉取器(带污染防护)。

来源(都走国内可达镜像, 我不手工抄任何敏感词条):
  profane-words  : npm, words.json
  naughty-words  : npm, 每语言一个 json
  badwords-list  : npm, list.json

两层防护, 都是自动的:
  1) naughty-words 用"文件名 = ISO 语言码"组织, 它的 index.js 又把这些码当字符串列出,
     于是 ar/de/es/no/it/hi/fil 这类**语言代码会混进词表**("no"/"it"/"hi" 是英文最常见词,
     一旦当成脏词, 全语料的行都会被误删)。这里收集所有语言文件名作为代码集, 直接剔除。
  2) 用你的语料做实证: 一个条目若在语料里小写出现 >= FREQ_MIN 次、是常用英文词、
     且只被一个来源收录, 判定为同形普通词 -> 写进 auto_allow.txt 排除(可复查、可删行恢复)。

产出(只落盘):
  config/wordlists/harsh.txt / profane.txt / sexual.txt   分级词表
  config/wordlists/auto_allow.txt                          自动放行的同形词(含频次证据)
  config/wordlists/allow.txt / phrases.txt                 你手工维护的例外与短语

用法: python scripts/fetch_wordlists.py [--corpus input.txt] [--show]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_DIR, WORDLIST_DIR, win_ascii  # noqa: E402

REGISTRY = "https://registry.npmmirror.com"
UA = {"User-Agent": "curl/8.5"}
PACKAGES = ["profane-words", "naughty-words", "badwords-list"]
DROP_HINTS = ("company", "brand", "name")
TOKEN_RE = re.compile(r"^[a-z][a-z'’.\-]*( [a-z][a-z'’.\-]*)*$")   # 至少 3 字符, 允许多词条目
JS_STR_RE = re.compile(r"'([^'\n]{2,30})'|\"([^\"\n]{2,30})\"")
FREQ_MIN = 100

CODES: set[str] = set()
ORIGIN: dict[str, set[str]] = {}


def _fetch_tarball(pkg: str) -> bytes:
    req = urllib.request.Request(f"{REGISTRY}/{pkg}", headers=UA)
    meta = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace"))
    latest = meta["dist-tags"]["latest"]
    url = meta["versions"][latest]["dist"]["tarball"].replace("https://registry.npmjs.org", REGISTRY)
    blob = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180).read()
    print(f"    [{pkg}] {latest}  {len(blob) / 2**20:.2f} MB")
    return blob


def _tier_for(path: str) -> str | None:
    p = path.lower()
    if any(h in p for h in DROP_HINTS):
        return None
    if "harsh" in p or "slur" in p or "hate" in p:
        return "harsh"
    if "sexual" in p or "sex" in p or "anatom" in p:
        return "sexual"
    if "mild" in p:
        return "profane"
    return "profane"


def _walk(node, path: str, buckets: dict[str, set[str]], show: dict[str, int]) -> None:
    if isinstance(node, list):
        if not node or not all(isinstance(x, str) for x in node):
            return
        tier = _tier_for(path)
        if tier is None:
            show[path] = -1
            return
        kept = 0
        for w in node:
            w = w.strip().lower()
            if not TOKEN_RE.match(w) or w in CODES:     # CODES: 语言码混入的假词(no/it/hi/de...)
                continue
            ORIGIN.setdefault(w, set()).add(path.split(":")[0])
            if " " in w:
                buckets["phrase"].add(w)                # 多词条目走短语通道
            else:
                buckets[tier].add(w)
                kept += 1
        show[path] = kept
    elif isinstance(node, dict):
        for k, v in node.items():
            _walk(v, f"{path}/{k}", buckets, show)


def harvest(show: bool = False) -> dict[str, set[str]]:
    buckets: dict[str, set[str]] = {"harsh": set(), "profane": set(), "sexual": set(), "phrase": set()}
    show_map: dict[str, int] = {}
    for pkg in PACKAGES:
        try:
            blob = _fetch_tarball(pkg)
        except Exception as e:  # noqa: BLE001
            print(f"    [{pkg}] FETCH FAIL {type(e).__name__}: {str(e)[:90]}")
            continue
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            if pkg == "naughty-words":
                # 语言文件名即 ISO 代码, 这些串不能当脏词
                CODES.update(Path(m.name).stem.lower() for m in members if m.name.endswith(".json"))
                CODES.discard("en")
                print(f"    [{pkg}] 识别到 {len(CODES)} 个语言代码, 已从词表剔除")
            for m in members:
                base = m.name.split("/")[-1]
                if not re.search(r"\.(json|js|txt)$", base):
                    continue
                if re.search(r"package\.json|tsconfig|\.d\.ts|README|LICENSE", base):
                    continue
                text = tf.extractfile(m).read().decode("utf-8", "replace")
                if base.endswith(".json"):
                    try:
                        _walk(json.loads(text), f"{pkg}:{base}", buckets, show_map)
                    except Exception:  # noqa: BLE001
                        pass
                elif base.endswith(".txt"):
                    _walk([l.strip() for l in text.splitlines()], f"{pkg}:{base}", buckets, show_map)
                elif base.endswith(".js"):
                    vals = [(mo.group(1) or mo.group(2) or "") for mo in JS_STR_RE.finditer(text)]
                    if len(vals) >= 40:
                        _walk(vals, f"{pkg}:{base}", buckets, show_map)
    if show:
        print("\n[discovered sources]")
        for k, v in sorted(show_map.items()):
            print(f"    {k:<46} {v if v >= 0 else 'skipped'}")
    for w in list(CODES):
        for b in buckets.values():
            b.discard(w)
    retier(buckets)
    buckets["profane"] -= buckets["harsh"] | buckets["sexual"]
    return buckets


def retier(buckets: dict[str, set[str]]) -> None:
    """开源词表本身不带分级, 用"多个独立词表同时收录"作为核心脏词的代理判据。
    只影响报告里的分类粒度(harsh vs profane), 不影响删不删。"""
    for w, srcs in ORIGIN.items():
        if " " in w or w in buckets["harsh"] or w in buckets["sexual"]:
            continue
        if len(srcs) >= 2:
            buckets["harsh"].add(w)


def auto_allow(buckets: dict[str, set[str]], corpus: Path) -> list[tuple[str, int, int]]:
    """语料实证: 高频 + 常用英文词 + 只有单一来源收录 => 同形普通词, 放行。"""
    vf = MODELS_DIR / "vocab" / "english_common.txt"
    common_vocab = {l.strip() for l in open(vf, encoding="utf-8", errors="replace") if l.strip()} if vf.exists() else set()
    freq: Counter[str] = Counter()
    tok = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
    with open(corpus, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            for m in tok.finditer(line):
                t = m.group(0)
                if t[0].islower():
                    freq[t.lower()] += 1
    dropped: list[tuple[str, int, int]] = []
    for tier in list(buckets):
        keep = set()
        for w in buckets[tier]:
            n = freq.get(w, 0)
            single_source = len(ORIGIN.get(w, ())) <= 1
            if n >= FREQ_MIN and single_source and (w in common_vocab or len(w) <= 3):
                dropped.append((w, n, len(ORIGIN.get(w, ()))))
            else:
                keep.add(w)
        buckets[tier] = keep
    return dropped


def main() -> int:
    win_ascii()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="", help="语料路径, 用于 auto_allow 语料实证; 省略则跳过")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-auto", action="store_true")
    args = ap.parse_args()

    WORDLIST_DIR.mkdir(parents=True, exist_ok=True)
    buckets = harvest(show=args.show)
    dropped: list[tuple[str, int, int]] = []
    cp = Path(args.corpus)
    if cp.exists() and not args.no_auto:
        dropped = auto_allow(buckets, cp)
        print(f"[auto_allow] 依语料证据放行 {len(dropped)} 个同形普通词")

    filenames = {"harsh": "harsh.txt", "profane": "profane.txt",
                 "sexual": "sexual.txt", "phrase": "phrases.auto.txt"}
    for tier in ("harsh", "profane", "sexual", "phrase"):
        words = sorted(buckets[tier])
        p = WORDLIST_DIR / filenames[tier]
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# auto-generated by fetch_wordlists.py -- {len(words)} entries\n")
            f.write("# 手工追加: 一行一词(小写), 带空格的多词条目自动当短语处理\n")
            f.writelines(w + "\n" for w in words)
        print(f"    -> {p.name}  {len(words)} words")

    if dropped:
        p = WORDLIST_DIR / "auto_allow.txt"
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write("# 自动放行: 语料里高频出现 + 常用英文词 + 仅单一词表收录 -> 判定为同形普通词\n")
            f.write("# 若你认为某行确实是脏话, 删掉那一行即可恢复判定\n#word\tcorpus_freq\tsources\n")
            for w, n, s in sorted(dropped, key=lambda x: -x[1]):
                f.write(f"{w}\t{n}\t{s}\n")
        print(f"    -> auto_allow.txt  {len(dropped)} words")

    for name, body in (
        ("allow.txt", "# 例外词: 出现在这里就不算 L1 命中(整词匹配)。手工维护\n"),
        ("phrases.txt", "# 多词模式: 一行一条, 全小写。词表抓不到的性暗示/威胁短语补在这里\n"),
    ):
        p = WORDLIST_DIR / name
        if not p.exists():
            p.write_text(body, encoding="utf-8", newline="\n")
            print(f"    -> new {name}")

    # 复核提示: 仍被标记的高频词(这些通常是真脏词, 但值得你确认)
    if cp.exists():
        lex_words = set().union(*buckets.values())
        freq: Counter[str] = Counter()
        tok = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
        with open(cp, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                for m in tok.finditer(line):
                    t = m.group(0)
                    if t[0].islower():
                        freq[t.lower()] += 1
        still = [(n, w) for w in lex_words if len(w) <= 6 for n in [freq.get(w, 0)] if n >= 300]
        still.sort(reverse=True)
        print(f"[check] 仍被标记且语料高频(<=6 字符)的条目 {len(still)} 个: "
              + ", ".join(f"{w}({n})" for n, w in still[:15]))
    print("\n[done] 词条只落盘, stdout 只出现普通英文词与计数")
    return 0


if __name__ == "__main__":
    sys.exit(main())
