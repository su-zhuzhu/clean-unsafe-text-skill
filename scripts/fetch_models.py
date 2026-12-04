"""从 hf-mirror 拉取过滤管线所需模型权重。

不使用 huggingface_hub 的下载器: hf-mirror 的 307/302 会跳到 cas-bridge.xethub.hf.co,
huggingface_hub 的 "Distant resource does not seem to be on huggingface.co" 主机校验会直接报错。
这里改用 curl 直连镜像, 支持断点续传(重复执行即续跑)。

用法:
  python scripts/fetch_models.py toxicity     # L2 分类模型 ONNX + tokenizer (~300 MB)
  python scripts/fetch_models.py gguf         # L3 Qwen3Guard-8B Q4_K_M (~5 GB)
  python scripts/fetch_models.py list --repo R
  python scripts/fetch_models.py all

只打印文件名 / 大小 / 状态码, 不打印任何文本内容。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MIRROR = os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                    # 技能根目录/
MODELS = Path(os.environ.get("FILTER_MODELS_DIR", str(ROOT / "models")))

TOXICITY_REPO = "Horizon-Labs/multilingual-toxicity-small"
TOXICITY_FILES = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "vocab.txt",
    "onnx/model_quantized.onnx",
]
GGUF_REPO_DEFAULT = "DevQuasar/Qwen.Qwen3Guard-Gen-8B-GGUF"
GGUF_FILE_DEFAULT = "Qwen.Qwen3Guard-Gen-8B.Q4_K_M.gguf"   # DevQuasar 仓库里的实际命名

# L5 NER: dslim/bert-base-NER 自带 onnx/ 子目录(BERT-base cased NER, 4/IOB2 标签)
NER_REPO = "dslim/bert-base-NER"
NER_FILES = [
    "onnx/model.onnx",
    "onnx/config.json",
    "onnx/tokenizer.json",
    "onnx/tokenizer_config.json",
    "onnx/vocab.txt",
    "onnx/special_tokens_map.json",
    "onnx/added_tokens.json",
    "config.json",
    "vocab.txt",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "README.md",
]


def _total_size(url: str) -> int:
    r = subprocess.run(["curl", "-sIL", "--max-time", "30", url], capture_output=True, text=True)
    for line in reversed(r.stdout.splitlines()):
        if line.lower().startswith("content-length:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    return 0


def _watch(tmp: Path, stop: object, name: str, total: int, base: int) -> None:
    """下载期间每 10 秒报一次 已下/总量/速度/ETA。"""
    t0 = time.time()
    last_t, last_n = t0, base
    while not stop.is_set():
        time.sleep(10)
        if stop.is_set():
            break
        try:
            n = tmp.stat().st_size if tmp.exists() else 0
        except OSError:
            continue
        dt = time.time() - last_t
        rate = (n - last_n) / dt if dt > 0 else 0
        last_t, last_n = time.time(), n
        pct = f"{100 * n / total:5.1f}%" if total else "  ?  "
        left = f"{(total - n) / rate / 60:5.1f}min" if (total and rate > 0) else "  ?  "
        print(f"    [dl] {name[:28]:28} {n / 2**20:8.1f}/{total / 2**20 if total else 0:8.1f} MB "
              f"{pct}  {rate / 2**20:5.2f} MB/s  ETA {left}", flush=True)


def _curl_get(url: str, dest: Path, *, optional: bool = False) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    total = _total_size(url)
    cmd = [
        "curl", "-L", "--fail", "--silent", "--show-error",
        "--retry", "3", "--retry-delay", "2", "--max-time", "0",
        "-C", "-", "-o", str(tmp), url,
    ]
    import threading
    stop = threading.Event()
    mon = threading.Thread(target=_watch, args=(tmp, stop, dest.name, total, have), daemon=True)
    if total > 20 * 2**20:
        mon.start()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        stop.set()
    if r.returncode != 0:
        err = (r.stderr or "").strip().splitlines()
        tag = "skip" if optional else "FAIL"
        print(f"    [{tag}] {dest.name}: {err[-1][:110] if err else 'curl rc=%d' % r.returncode}", flush=True)
        return False
    if tmp.exists():
        shutil.move(str(tmp), str(dest))
    print(f"    [ok] {dest.relative_to(ROOT)}  {dest.stat().st_size / 2**20:.1f} MB"
          + ("  (续传完成)" if have else ""), flush=True)
    return True


def fetch(repo: str, files: list[str], dest_dir: Path, optional: bool = False) -> Path:
    print(f"[repo ] {repo}\n[mirror] {MIRROR}\n[dest ] {dest_dir}")
    for f in files:
        _curl_get(f"{MIRROR}/{repo}/resolve/main/{f}", dest_dir / f, optional=optional)
    return dest_dir


def list_files(repo: str) -> list[str]:
    url = f"{MIRROR}/api/models/{repo}"
    r = subprocess.run(["curl", "-sSL", "--max-time", "30", url], capture_output=True, text=True)
    try:
        d = json.loads(r.stdout)
    except Exception:
        print(f"[list] 解析失败: {r.stdout[:120]}")
        return []
    names = [s["rfilename"] for s in d.get("siblings", [])]
    print(f"[list] {repo}: {len(names)} files")
    for n in names:
        print("   ", n)
    return names


def pick_q4_k_m(repo: str) -> str | None:
    names = [n for n in list_files(repo) if n.lower().endswith(".gguf")]
    for key in ("Q4_K_M", "Q4_K_S", "IQ4_XS", "Q4"):
        hit = [n for n in names if key.upper() in n.upper()]
        if hit:
            print(f"[pick] -> {hit[0]}")
            return hit[0]
    print("[pick] 没找到 Q4 档, 请手工 --file 指定")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="fetch pipeline models through hf-mirror")
    ap.add_argument("what", choices=["toxicity", "ner", "gguf", "all", "list"])
    ap.add_argument("--repo", default=GGUF_REPO_DEFAULT)
    ap.add_argument("--file", default=None)
    args = ap.parse_args()

    if args.what == "list":
        list_files(args.repo)
    elif args.what == "toxicity":
        fetch(TOXICITY_REPO, TOXICITY_FILES, MODELS / "multilingual-toxicity-small", optional=True)
    elif args.what == "ner":
        fetch(NER_REPO, NER_FILES, MODELS / "bert-base-NER", optional=True)
    elif args.what == "gguf":
        fname = args.file or pick_q4_k_m(args.repo)
        if not fname:
            return 1
        fetch(args.repo, [fname], MODELS / "gguf")
    else:
        fetch(TOXICITY_REPO, TOXICITY_FILES, MODELS / "multilingual-toxicity-small", optional=True)
        fetch(NER_REPO, NER_FILES, MODELS / "bert-base-NER", optional=True)
        fname = args.file or pick_q4_k_m(args.repo)
        if fname:
            fetch(args.repo, [fname], MODELS / "gguf")

    print("\n[total]")
    for p in sorted(MODELS.rglob("*")):
        if p.is_file() and not p.name.endswith(".part"):
            print(f"    {p.relative_to(ROOT)}  {p.stat().st_size / 2**20:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
