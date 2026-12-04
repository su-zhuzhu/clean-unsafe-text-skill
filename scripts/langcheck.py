"""L4 语言层: 剔除非英语语句。

信号分强弱:
  strong -> nonlatin  出现非拉丁字母(中日韩/西里尔/阿拉伯...)
  strong -> diacritic 带变音符号或西语倒问号(¡¿)的词, 且不是 loanwords 例外
  strong -> langid    langdetect 判为非 en, 或 en 置信度过低
  strong -> unknown   词典里查不到的小写词 >= unknown_min 个 (1 个记 unknown1, 只算 weak)

口语/俚语常常不在正式词典里(yeah/gonna/innit), 所以有 config/wordlists/lang_allow.txt 兜底;
按 rejected.tsv 的实际情况往上加即可。词典缺失时自动退化为前三种信号。

用法: python scripts/langcheck.py     # 自检, 只用合成例句
"""
from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_DIR, WORDLIST_DIR, load_config, norm_unicode  # noqa: E402

VOCAB_FILE = MODELS_DIR / "vocab" / "english_words.txt"
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
ANY_WORD_RE = re.compile(r"[^\x00-\x7F]|[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’\-]*")
SPACISH = set("¡¿«»")
EXTRA_VOCAB = {"ll", "re", "ve", "s", "t", "d", "m", "n", "uff", "gonna", "wanna", "gotta",
               "yeah", "yep", "yup", "nah", "aight", "innit", "ain't", "aint", "cuz", "coz",
               "dude", "bro", "brah", "ok", "okay", "k", "yo", "hm", "hmm", "tsk", "uh", "uhh",
               "um", "umm", "eh", "huh", "aha", "ooh", "oooh", "aw", "aww", "ick", "psst", "nuh"}


def is_latin(c: str) -> bool:
    o = ord(c)
    return 0x41 <= o <= 0x5A or 0x61 <= o <= 0x7A or 0xC0 <= o <= 0x24F


@dataclass
class LangResult:
    flags: set[str] = field(default_factory=set)
    unknown: list[str] = field(default_factory=list)
    odd: list[str] = field(default_factory=list)
    detected: str = ""

    @property
    def strong(self) -> bool:
        return bool({"nonlatin", "diacritic", "langid", "unknown"} & self.flags)

    @property
    def weak(self) -> bool:
        return "unknown1" in self.flags


class LangChecker:
    def __init__(self, cfg: dict | None = None, use_langid: bool = True):
        self.cfg = cfg or load_config()
        lc = self.cfg.get("language", {})
        self.min_len = int(lc.get("vocab_min_len", 4))
        self.unknown_min = int(lc.get("unknown_min", 2))
        self.ignore_capitalized = bool(lc.get("ignore_capitalized", True))
        self.use_langid = use_langid and bool(lc.get("use_langid", True))
        self.vocab: set[str] = set()
        if VOCAB_FILE.exists():
            with open(VOCAB_FILE, "r", encoding="utf-8", errors="replace") as f:
                self.vocab = {l.strip().lower() for l in f if l.strip()}
        self.loan = self._words(WORDLIST_DIR / "loanwords.txt")
        self.allow = self._words(WORDLIST_DIR / "lang_allow.txt") | EXTRA_VOCAB
        self._det = None
        if self.use_langid:
            try:
                import langdetect
                from langdetect import DetectorFactory

                DetectorFactory.seed = 0          # 关键: 否则同一行多次结果不稳定
                self._det = langdetect
            except Exception as e:  # noqa: BLE001
                print(f"[L4] langdetect 不可用({type(e).__name__}), 只用词表+字符判断")
                self.use_langid = False

    @staticmethod
    def _words(p: Path) -> set[str]:
        if not p.exists():
            return set()
        out = set()
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                w = line.split("#", 1)[0].strip().lower()
                if w:
                    out.add(w)
                    out.add(norm_unicode(w))
        return out

    @property
    def meta(self) -> dict:
        return {"vocab": len(self.vocab), "loanwords": len(self.loan), "lang_allow": len(self.allow),
                "langid": self.use_langid, "unknown_min": self.unknown_min,
                "strong": self.cfg["language"]["strong_flags"], "weak": self.cfg["language"]["weak_flags"]}

    # ------------------------------------------------------------ 子检查

    def _script_check(self, line: str, r: LangResult) -> None:
        nonlatin = [c for c in line if not c.isascii() and unicodedata.category(c) == "Lo" and not is_latin(c)]
        if nonlatin:
            r.flags.add("nonlatin")
            r.odd.extend(nonlatin[:4])
            return
        for w in ANY_WORD_RE.findall(line):
            if w in SPACISH:
                r.flags.add("diacritic")
                r.odd.append(w)
                continue
            if len(w) < 2 or w.isascii():
                continue
            base = norm_unicode(w)
            if base in self.loan or base in self.allow or base in self.vocab or w in SPACISH:
                continue
            r.flags.add("diacritic")
            r.odd.append(w)

    def _is_known(self, t: str) -> bool:
        if not t or t in self.allow or t in self.loan:
            return True
        if "'" in t or "’" in t:
            parts = [p for p in re.split(r"['’]", t) if p]
            if all(p in self.vocab or p in EXTRA_VOCAB or p in self.allow for p in parts):
                return True
        flat = re.sub(r"[-.]", "", t)
        if flat in self.vocab:
            return True
        for suf in ("s", "ed", "ing", "er", "ers", "est", "ly", "ies", "es"):
            if t.endswith(suf) and len(t) > len(suf) + 1:
                stem = t[: -len(suf)]
                if stem in self.vocab or stem + "e" in self.vocab or t[:-1] in self.vocab:
                    return True
        return False

    def _vocab_check(self, line: str, r: LangResult) -> None:
        if not self.vocab:
            return
        unknown = set()
        for m in WORD_RE.finditer(line):
            tok = m.group(0)
            if self.ignore_capitalized and tok[0].isupper() and not tok.isupper():
                continue                                   # 专名交给 L5
            if tok.isupper() and len(tok) <= 4:
                continue                                   # 缩写/喊话
            t = tok.lower().strip("'’-")
            if len(t) < self.min_len or t in self.vocab:
                continue
            if not self._is_known(t):
                unknown.add(t)
        n = len(unknown)
        r.unknown = sorted(unknown)[:6]
        if n >= self.unknown_min:
            r.flags.add("unknown")
        elif n == 1:
            r.flags.add("unknown1")

    # ------------------------------------------------------------ 对外

    def detect_tag(self, line: str) -> str:
        """单独跑一次语言识别, 结果缓存进 scores.tsv, 之后重算词法层就不用再跑。"""
        if not self.use_langid or len(line) < 12:
            return ""
        try:
            top = self._det.detect_langs(line[:600])[0]
            return f"{top.lang}:{top.prob:.2f}"
        except Exception:  # noqa: BLE001
            return ""

    def check(self, line: str, lid: str | None = None) -> LangResult:
        """lid 传入缓存的识别结果时跳过 langdetect(lid="" 表示当时判不出, 也不重跑)。"""
        r = LangResult()
        if not line.strip():
            return r
        self._script_check(line, r)
        self._vocab_check(line, r)
        if lid is not None:
            r.detected = lid
            if lid and "nonlatin" not in r.flags:
                lang, _, prob = lid.partition(":")
                if lang != "en" or float(prob or 1) < 0.55:
                    self._demote_langid(r)
            return r
        if self.use_langid and "nonlatin" not in r.flags:
            tag = self.detect_tag(line)
            r.detected = tag
            if tag:
                lang, _, prob = tag.partition(":")
                if lang != "en" or float(prob or 1) < 0.55:
                    self._demote_langid(r)
        return r

    @staticmethod
    def _demote_langid(r: LangResult) -> None:
        """langdetect 在 5-8 词短句上很不可靠(实测 93% 的命中没有任何其他证据)。
        只有当同时存在非拉丁字符 / 变音符号 / 词典外词时才算 langid 强判据, 否则降级为 langid_weak。"""
        if r.flags & {"nonlatin", "diacritic", "unknown"}:
            r.flags.add("langid")
        else:
            r.flags.add("langid_weak")


def selftest() -> int:
    lc = LangChecker()
    print("[L4 meta]", lc.meta)
    for t in ["I have been waiting for you all day.",
              "Bueno, eso es todo lo que tengo aqui.",
              "Cafe con leche, please.",
              "This line has 乱码 in it.",
              "Yeah, gonna head out early tonight.",
              "Don't worry about it, okay?"]:
        r = lc.check(t)
        fl = ",".join(sorted(r.flags)) or "-"
        print(f"  flags={fl:24} unknown={r.unknown} lang={r.detected or '-'}  << {t[:26]}")
    return 0


if __name__ == "__main__":
    win = sys.stdout
    try:
        win.reconfigure(errors="backslashreplace")
    except Exception:  # noqa: BLE001
        pass
    sys.exit(selftest())
