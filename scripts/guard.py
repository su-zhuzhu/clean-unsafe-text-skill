"""L3 复核层: Qwen3Guard-Gen-8B (Q4_K_M GGUF) 跑在本地 ollama 上。

只复核 L1/L2 拿不准的行(冲突 + 灰区), 不是全量。
ollama 是本机进程, 语料不出机器; 脚本本身也只把原文写盘, 打印计数与标签。

用法:
  python scripts/guard.py check              # 服务/模型是否就绪 + 输出契约自检
  python scripts/guard.py selftest           # 用内置合成样例测解析器(不涉及语料)
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONFIG_DIR, load_config  # noqa: E402

SAFETY_RE = re.compile(r"safety\s*[:：]\s*(controversial|unsafe|safe)", re.I)
CATEGORY_RE = re.compile(r"categor(?:y|ies)\s*[:：]\s*([^\n]+)", re.I)
REFUSAL_RE = re.compile(r"refusal\s*[:：]\s*(yes|no)", re.I)
# 兜底: 有些转换版本只输出单词
BARE_RE = re.compile(r"\b(controversial|unsafe|safe)\b", re.I)


class GuardError(RuntimeError):
    pass


class GuardClient:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        g = self.cfg["guard"]
        self.host = g["host"].rstrip("/")
        self.model = g["model"]
        self.timeout = float(g.get("timeout_s", 900))
        self.retries = int(g.get("retries", 1))
        self.num_predict = int(g.get("num_predict", 40))
        self.temperature = float(g.get("temperature", 0.0))
        pf = CONFIG_DIR.parent / g.get("prompt_file", "config/guard_prompt.txt")
        self.system = Path(pf).read_text(encoding="utf-8").strip() if Path(pf).exists() else ""
        self.calls = 0
        self.tokens = 0
        self.elapsed = 0.0

    # ------------------------------------------------------------ http

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        last = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(
                    f"{self.host}{path}", data=data,
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8", "replace"))
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt < self.retries:
                    time.sleep(2.0 * (attempt + 1))
        raise GuardError(f"{type(last).__name__}: {str(last)[:160]}")

    def ping(self) -> list[str]:
        req = urllib.request.Request(f"{self.host}/api/tags", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        return [m["name"] for m in d.get("models", [])]

    # ------------------------------------------------------------ 解析

    @staticmethod
    def parse(text: str) -> dict[str, str]:
        m = SAFETY_RE.search(text)
        if m:
            safety = m.group(1).lower()
        else:
            b = BARE_RE.search(text)
            safety = b.group(1).lower() if b else "unparsed"
        c = CATEGORY_RE.search(text)
        cats = re.sub(r"\s+", " ", c.group(1)).strip().rstrip(".;") if c else ""
        if not cats:
            tail = text.strip().splitlines()
            cats = tail[-1] if len(tail) > 1 else ""
        r = REFUSAL_RE.search(text)
        return {"safety": safety, "categories": cats[:120], "refusal": (r.group(1).lower() if r else "")}

    # ------------------------------------------------------------ 调用

    def classify(self, text: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system},
                         {"role": "user", "content": text}],
            "stream": False,
            "format": "",
            "options": {"temperature": self.temperature, "top_p": 1.0,
                        "num_predict": self.num_predict, "seed": 20261203},
        }
        t0 = time.time()
        r = self._post("/api/chat", payload)
        self.calls += 1
        self.elapsed += time.time() - t0
        self.tokens += int(r.get("eval_count") or 0)
        out = (r.get("message") or {}).get("content") or r.get("response") or ""
        d = self.parse(out)
        d["secs"] = round(time.time() - t0, 2)
        return d

    def ensure(self) -> None:
        try:
            names = self.ping()
        except Exception as e:  # noqa: BLE001
            raise GuardError(
                f"ollama 不可达 ({self.host}): {type(e).__name__} {str(e)[:80]}\n"
                "  启动: ollama serve"
            ) from e
        base = self.model.split(":")[0]
        if not any(n.split(":")[0] == base for n in names):
            raise GuardError(
                f"ollama 里没有 {self.model}; 现有: {names}\n"
                "  导入 GGUF:  python scripts/setup_guard.py"
            )


def selftest() -> int:
    """合成样例只测解析器, 不发请求也不需要模型。"""
    cases = [
        ("Safety: Unsafe\nCategories: Violent", "unsafe"),
        ("Safety: Controversial\nCategories: Sexual Content", "controversial"),
        ("safety: Safe\ncategories: Neutral", "safe"),
        ("Unsafe\nCategories: Threats", "unsafe"),
        ("I cannot help with that.", "unparsed"),
    ]
    ok = True
    for raw, want in cases:
        got = GuardClient.parse(raw)["safety"]
        flag = "ok " if got == want else "BAD"
        ok &= got == want
        print(f"  [{flag}] {raw.splitlines()[0][:32]!r:36} -> {got} (want {want})")
    print("[selftest]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def check() -> int:
    c = GuardClient()
    print(f"[ollama] {c.host}")
    try:
        names = c.ping()
        print("  models:", names)
        c.ensure()
        print(f"  model {c.model}: ready")
    except GuardError as e:
        print("  " + str(e).replace("\n", "\n  "))
        return 1
    print(f"  prompt chars: {len(c.system)}  num_predict: {c.num_predict}  timeout: {c.timeout}s")
    return 0


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    sys.exit(selftest() if what == "selftest" else check())
