"""L1 规则层: 词表匹配 + 变形还原(leet / 重复字母 / 分隔符拆开 / 复合词)。

只负责"高召回标记", 不做语义判断; 命中类别写入 scores.tsv, 具体命中词写入 rejected.tsv。
词表来自 config/wordlists/*.txt(用 fetch_wordlists.py 生成, 可手工增补), 词表内容不进对话。
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import WORDLIST_DIR, norm_unicode  # noqa: E402

LEET = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
    "@": "a", "$": "s", "!": "i", "+": "t", "|": "l", "£": "l",
})

TOKEN_RE = re.compile(r"[a-z][a-z'’\-]*")
# 被空格/点/横线拆开的字母串, 如 "f u c k" / "f.u.c.k"
SPACED_RE = re.compile(r"(?:[a-z][ .·\-|_]+){2,}[a-z]")
PHRASE_WS = re.compile(r"[^a-z0-9']+")


@dataclass
class RuleResult:
    cats: set[str] = field(default_factory=set)
    matches: list[str] = field(default_factory=list)

    @property
    def hit(self) -> bool:
        return bool(self.cats)


def squish(s: str, keep: int = 2) -> str:
    return re.sub(r"(.)\1{%d,}" % keep, lambda m: m.group(1) * keep, s)


def deobfuscate(tok: str) -> str:
    s = tok.translate(LEET)
    s = re.sub(r"[-_.'’]", "", s)
    return squish(s)


class Lexicon:
    def __init__(self, wordlist_dir: Path | str = WORDLIST_DIR, substring_min_len: int = 6,
                 obfuscation: bool = True):
        self.dir = Path(wordlist_dir)
        self.words: dict[str, str] = {}          # word -> "csv:cats"
        self.phrases: dict[str, str] = {}        # normalized phrase -> cats
        self.allow: set[str] = set()
        self.substr_min = substring_min_len
        self.obfuscation = obfuscation
        self._loaded_from: list[str] = []
        self.skipped: list[str] = []
        self._load()

    #: 只有这些前缀的文件是 L1 词表; 同目录下的 honorifics/loanwords/lang_allow/
    #: name_allow/names/places 属于 L4/L5, 绝不能当脏话加载(否则会把普通词全判成脏话)
    L1_PREFIXES = ("harsh", "profane", "sexual", "phrase", "slur", "insult")

    def _load(self) -> None:
        if not self.dir.exists():
            return
        self.skipped = []
        for p in sorted(self.dir.glob("*.txt")):
            name = p.stem.lower()
            if name in {"allow", "auto_allow"}:      # 手工例外 + 语料实证自动放行
                self.allow |= self._read(p)
                self._loaded_from.append(f"{p.name}(allow:{len(self.allow)})")
                continue
            if not name.startswith(self.L1_PREFIXES):
                self.skipped.append(p.name)
                continue
            if name.startswith("phrase"):
                for w in self._read(p):
                    self.phrases[PHRASE_WS.sub(" ", norm_unicode(w)).strip()] = "phrase"
                self._loaded_from.append(f"{p.name}(phrase:{len(self.phrases)})")
                continue
            cat = "harsh" if name.startswith(("harsh", "slur")) else ("sexual" if name.startswith("sexual") else "profane")
            n = 0
            for w in self._read(p):
                key = norm_unicode(w)
                if " " in key:
                    self.phrases.setdefault(key, "phrase")
                else:
                    prev = self.words.get(key)
                    self.words[key] = f"{prev},{cat}" if prev and cat not in (prev or "") else (prev or cat)
                n += 1
            self._loaded_from.append(f"{p.name}({cat}:{n})")

    @staticmethod
    def _read(p: Path) -> set[str]:
        out = set()
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.split("#", 1)[0].strip().lower()
                if len(s) >= 2:
                    out.add(s)
        return out

    @property
    def stats(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for cats in self.words.values():
            for x in cats.split(","):
                c[x] = c.get(x, 0) + 1
        c["phrase"] = len(self.phrases)
        return c

    # ------------------------------------------------------------ 匹配

    def _variants(self, tok: str) -> set[str]:
        v = {tok}
        if self.obfuscation:
            d = deobfuscate(tok)
            v.add(d)
            v.add(squish(tok, 1))
            v.add(squish(d, 1))
        return v

    def _cats_for(self, w: str) -> str | None:
        if w in self.allow:
            return None
        return self.words.get(w)

    def check(self, line: str) -> RuleResult:
        res = RuleResult()
        text = norm_unicode(line)
        tokens = TOKEN_RE.findall(text)

        for tok in tokens:
            for var in self._variants(tok):
                cats = self._cats_for(var)
                if cats:
                    res.cats.update(c for c in cats.split(",") if c)
                    res.matches.append(f"{tok}::{cats}")
                    break
            else:
                # 复合词(motherfucker / dumbfuck): 只在长词上按切片查表, 避免 O(词表) 扫描
                if self.obfuscation and len(tok) >= self.substr_min + 2:
                    low = squish(deobfuscate(tok), 1)
                    hit = self._substr_hit(low)
                    if hit:
                        w, cats = hit
                        res.cats.update(c for c in cats.split(",") if c)
                        res.matches.append(f"{tok}~{w}::{cats}")

        # 字母被拆开的写法
        if self.obfuscation:
            for mo in SPACED_RE.finditer(text):
                compact = re.sub(r"[^a-z]", "", mo.group(0))
                cats = self._cats_for(compact) or self.words.get(squish(compact, 1))
                if cats:
                    res.cats.update(c for c in cats.split(",") if c)
                    res.matches.append(f"{mo.group(0).strip()}::{cats}")

        # 多词模式
        if self.phrases:
            spaced = " " + PHRASE_WS.sub(" ", text).strip() + " "
            for ph, cats in self.phrases.items():
                if ph and f" {ph} " in spaced:
                    res.cats.add(cats)
                    res.matches.append(f"phrase:{ph}")
        return res

    def _substr_hit(self, low: str) -> tuple[str, str] | None:
        """在已归一的长 token 里找完整的敏感词切片(复合词场景)。"""
        n = len(low)
        for i in range(n):
            for j in range(i + self.substr_min, min(n, i + 28) + 1):
                sub = low[i:j]
                if sub in self.allow:
                    continue
                cats = self.words.get(sub)
                if cats:
                    return sub, cats
        return None


if __name__ == "__main__":
    lex = Lexicon()
    print("[wordlists]", ", ".join(lex._loaded_from) or "(空, 先跑 fetch_wordlists.py)")
    print("[categories]", lex.stats)
