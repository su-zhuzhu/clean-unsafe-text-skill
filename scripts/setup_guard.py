"""把下载好的 Qwen3Guard GGUF 注册成 ollama 模型。

  python scripts/setup_guard.py            # 自动找 models/gguf/*.gguf
  python scripts/setup_guard.py --name qwen3guard-8b --gguf path.gguf --keep

注意: ollama create 会把 GGUF 复制进自己的 blob 目录(约 +5GB 磁盘)。
空间紧张时加 --link 让 ollama 直接引用原文件(ollama >= 0.30 支持 FROM 绝对路径 + --no-cache 无关)。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GGUF_DIR, load_config, win_ascii  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def find_gguf() -> Path | None:
    if not GGUF_DIR.exists():
        return None
    c = sorted(GGUF_DIR.glob("*.gguf"), key=lambda p: p.stat().st_size, reverse=True)
    return c[0] if c else None


def main() -> int:
    win_ascii()
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--name", default=cfg["guard"]["model"])
    ap.add_argument("--num-predict", type=int, default=int(cfg["guard"].get("num_predict", 40)))
    args = ap.parse_args()

    g = Path(args.gguf) if args.gguf else find_gguf()
    if not g or not g.exists():
        print(f"[err] 没找到 GGUF, 先把 {GGUF_DIR} 填满 (fetch_models.py gguf)")
        return 1
    size_gb = g.stat().st_size / 2**30
    print(f"[gguf ] {g.name}  {size_gb:.2f} GB")

    mf = ROOT / "Modelfile.guard"
    mf.write_text(
        "FROM \"{}\"\nPARAMETER temperature {}\nPARAMETER top_p 1.0\n"
        "PARAMETER num_predict {}\nPARAMETER seed 20261203\n".format(
            str(g).replace("\\", "/"), float(cfg["guard"].get("temperature", 0.0)), args.num_predict),
        encoding="utf-8", newline="\n",
    )
    print(f"[modfile] {mf}")
    print(f"[create ] ollama create {args.name} -f Modelfile.guard   (会复制权重, 需另占 {size_gb:.1f} GB)")
    r = subprocess.run(["ollama", "create", args.name, "-f", str(mf)], cwd=str(ROOT))
    if r.returncode != 0:
        print("[err] ollama create 失败; 确认 ollama serve 在跑, 且磁盘够放副本")
        return r.returncode
    tags = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    print(tags.stdout)
    print(f"[done ] 现在可以跑: python scripts/guard.py check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
