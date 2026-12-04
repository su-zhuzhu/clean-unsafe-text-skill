"""L4 英语词典获取。

GitHub / jsdelivr 在本机被 reset, 所以走两条可达路径, 取到的词表合并成一个文件:
  1) hf-mirror 数据集 Maximax67/English-Valid-Words (全量有效英文词, 优先)
  2) npm 包 english-words (registry.npmmirror.com, 约 8 万常用词, 兜底)

产出: models/vocab/english_words.txt  (一行一小写词)
只打印数量, 不打印词条。

用法: python scripts/fetch_dict.py
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_DIR, win_ascii  # noqa: E402

MIRROR = "https://hf-mirror.com"
REGISTRY = "https://registry.npmmirror.com"
UA = {"User-Agent": "curl/8.5"}
DATASET = "Maximax67/English-Valid-Words"
NPM_PKG = "english-words"
WORD_RE = re.compile(r"^[a-z][a-z'’\-\. ]{1,30}$")

VOCAB_DIR = MODELS_DIR / "vocab"
VOCAB_FILE = VOCAB_DIR / "english_words.txt"        # 大表(含专名), 给 L4 判"未知词", 宁松勿严
COMMON_FILE = VOCAB_DIR / "english_common.txt"      # 常用英文词, 给 L5 判"像不像专名", 必须干净


def _get(url: str, timeout: int = 120) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _dl(url: str, dest: Path, optional: bool = True) -> bool:
    """复用 fetch_models 的 curl 下载器: 带 已下/总量/速度/ETA 的进度汇报和断点续传。"""
    from fetch_models import _curl_get

    return _curl_get(url, dest, optional=optional)


def from_hf_dataset(into: set[str]) -> int:
    try:
        meta = json.loads(_get(f"{MIRROR}/api/datasets/{DATASET}", 60).decode("utf-8", "replace"))
    except Exception as e:  # noqa: BLE001
        print(f"    [dataset] 元数据失败 {type(e).__name__}: {str(e)[:80]}")
        return 0
    files = [s["rfilename"] for s in meta.get("siblings", [])]
    texty = [f for f in files if f.lower().endswith((".txt", ".jsonl", ".csv", ".json"))]
    print(f"    [dataset] {DATASET}: {len(files)} files, 文本类 {texty[:6]}")
    n = 0
    for f in texty:
        if re.search(r"README|metadata|dataset_info|\.gitattributes", f, re.I):
            continue
        url = f"{MIRROR}/datasets/{DATASET}/resolve/main/{f}"
        tmp = VOCAB_DIR / ("_tmp_" + os.path.basename(f))
        if not _dl(url, tmp):
            print(f"    [dataset] {f} 下载失败, 跳过")
            continue
        try:
            blob = tmp.read_text(encoding="utf-8", errors="replace")
        finally:
            tmp.unlink(missing_ok=True)
        got = 0
        if f.endswith(".jsonl"):
            for line in blob.splitlines():
                try:
                    d = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                for v in d.values():
                    if isinstance(v, str) and WORD_RE.match(v.strip().lower()):
                        into.add(v.strip().lower())
                        got += 1
        elif f.endswith(".json"):
            try:
                data = json.loads(blob)
            except Exception:  # noqa: BLE001
                continue
            stack = [data]
            while stack:
                cur = stack.pop()
                if isinstance(cur, list):
                    stack.extend(cur)
                elif isinstance(cur, dict):
                    stack.extend(cur.values())
                elif isinstance(cur, str) and WORD_RE.match(cur.strip().lower()):
                    into.add(cur.strip().lower())
                    got += 1
        else:
            for line in blob.splitlines():
                w = line.split(",")[0].strip().strip('"').lower()
                if WORD_RE.match(w):
                    into.add(w)
                    got += 1
        print(f"    [dataset] {f}: +{got} 条")
        n += got
    return n


def from_npm(into: set[str]) -> int:
    try:
        meta = json.loads(_get(f"{REGISTRY}/{NPM_PKG}", 60).decode("utf-8", "replace"))
        v = meta["dist-tags"]["latest"]
        url = meta["versions"][v]["dist"]["tarball"].replace("https://registry.npmjs.org", REGISTRY)
        blob = _get(url, 180)
    except Exception as e:  # noqa: BLE001
        print(f"    [npm] {NPM_PKG} 失败 {type(e).__name__}: {str(e)[:80]}")
        return 0
    n = 0
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            base = m.name.split("/")[-1]
            if not re.search(r"\.(json|txt)$", base) or base == "package.json":
                continue
            text = tf.extractfile(m).read().decode("utf-8", "replace")
            try:
                data = json.loads(text)
            except Exception:  # noqa: BLE001
                data = [l.strip() for l in text.splitlines()]
            stack = [data]
            while stack:
                cur = stack.pop()
                if isinstance(cur, list):
                    stack.extend(cur)
                elif isinstance(cur, dict):
                    stack.extend(cur.values())
                elif isinstance(cur, str) and WORD_RE.match(cur.strip().lower()):
                    into.add(cur.strip().lower())
                    n += 1
    print(f"    [npm] {NPM_PKG} {v}: +{n} 条")
    return n


def main() -> int:
    win_ascii()
    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    big: set[str] = set()
    npm: set[str] = set()
    if "--common-only" in sys.argv and VOCAB_FILE.exists():
        from_npm(npm)
        npm |= {"i", "a"}
        with open(COMMON_FILE, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(sorted(npm)) + "\n")
        print(f"[vocab] {COMMON_FILE.name}: {len(npm)} 条 (只用 npm 常用词, 跳过数据集)")
        for probe in ("liberty", "city", "vespucci", "michael", "daniels", "beach"):
            print(f"    probe {probe:<10} common={probe in npm}")
        return 0
    n_dataset = from_hf_dataset(big)
    n_npm = from_npm(npm)          # npm 包 english-words 是常用词表, 相对干净
    big |= npm
    big.update({"i", "a"})
    common = set(npm)              # 数据集那份含大量人名地名, 只能当宽口径"合法英文词"用
    if len(big) < 1000 or len(common) < 1000:
        print("[err] 词表太少, L4/L5 会退化")
        return 1
    for path, words in ((VOCAB_FILE, big), (COMMON_FILE, common)):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(sorted(words)) + "\n")
        print(f"[vocab] {path.name}: {len(words)} 条  {path.stat().st_size / 2**20:.1f} MB")
    for probe in ("liberty", "city", "vespucci", "michael", "daniels", "beach"):
        print(f"    probe {probe:<10} big={probe in big} common={probe in common}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
