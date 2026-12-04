"""下载测速 / 选源。

对若干候选源分别测「单连接」与「多连接并发」吞吐, 用来判断是单连接限速还是整体带宽受限,
并挑出可用的下载源。只打印速度与状态码, 不打印内容。

用法:
  python scripts/netprobe.py [每连接秒数]
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.request

HF_GGUF = (
    "https://hf-mirror.com/DevQuasar/Qwen.Qwen3Guard-Gen-8B-GGUF/resolve/main/"
    "Qwen.Qwen3Guard-Gen-8B.Q4_K_M.gguf"
)
HF_ONNX = (
    "https://hf-mirror.com/Horizon-Labs/multilingual-toxicity-small/resolve/main/"
    "onnx/model_quantized.onnx"
)


def _pull(url: str, offset: int, budget: float, res: dict, key: str) -> None:
    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-", "User-Agent": "curl/8.5"})
    n = 0
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            res[key + "_status"] = r.status
            while time.time() - t0 < budget:
                chunk = r.read(512 * 1024)
                if not chunk:
                    break
                n += len(chunk)
    except Exception as e:  # noqa: BLE001
        res[key + "_err"] = f"{type(e).__name__}:{str(e)[:70]}"
    res[key] = n


def probe(url: str, conns: int, budget: float) -> float:
    res: dict = {}
    ths = [threading.Thread(target=_pull, args=(url, 50_000_000 + i * 30_000_000, budget, res, f"c{i}")) for i in range(conns)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.time() - t0
    total = sum(v for k, v in res.items() if k.startswith("c") and isinstance(v, int) and len(k) <= 3)
    bps = total / wall / 2**20
    err = next((v for k, v in res.items() if k.endswith("_err")), None)
    st = next((v for k, v in res.items() if k.endswith("_status")), None)
    print(f"    conns={conns:<2} {bps:6.2f} MB/s  {bps*8:5.0f} Mbps  status={st}  err={err or '-'}")
    return bps


def modelscope_speed() -> None:
    """用 ModelScope 上官方 Qwen3Guard-8B 仓库的某个大文件分片测速。"""
    print("\n=== ModelScope 侧 ===")
    api = "https://modelscope.cn/api/v1/models/Qwen/Qwen3Guard-Gen-8B/repo?Revision=master&FilePath=model-00001-of-00005.safetensors"
    r = subprocess.run(["curl", "-sSIL", "--max-time", "30", api], capture_output=True, text=True)
    hdr = r.stdout
    loc = [l.split(": ", 1)[1].strip() for l in hdr.splitlines() if l.lower().startswith("location:")]
    size = [l.split(": ", 1)[1].strip() for l in hdr.splitlines() if l.lower().startswith("content-length")]
    print(f"    redirect: {loc[-1][:90] if loc else '(none)'}")
    print(f"    content-length: {size[-1] if size else '(none)'}")
    if loc:
        probe(loc[-1], 1, 8)
        probe(loc[-1], 4, 8)


def main() -> int:
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    for name, url in (("hf-mirror GGUF", HF_GGUF), ("hf-mirror ONNX", HF_ONNX)):
        print(f"\n=== {name} ===")
        s = probe(url, 1, budget)
        p = probe(url, 4, budget)
        print(f"    并发收益 x{p/s:.1f}" if s else "    (单连接无数据)")
    modelscope_speed()
    return 0


if __name__ == "__main__":
    sys.exit(main())
