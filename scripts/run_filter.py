"""五层语料过滤主管线。

  stats     语料统计(只有数字)
  lex       只跑词法层(L1/L4/L5-rule), 看各层杀伤, 不写缓存
  discover  导出高频专名候选清单, 供你填 names.txt/places.txt
  score     全量跑模型层(L2 毒性 + L5 NER) -> out/<stem>.scores.tsv  (只缓存模型输出)
  review    L3 Qwen3Guard 复核 L1/L2 冲突行 + L2 灰区行 -> out/<stem>.guard.tsv
  build     词法层现算 + 模型缓存 + L3 结论 -> clean.txt / rejected.tsv / review.tsv / reports
  pipeline  score -> review -> build

要点: scores.tsv 只存模型分数。L1/L4/L5-规则 每次 build 现场重算(106k 行 ~1-2 分钟),
所以你改名单或阈值之后只需要 build, 不用重跑 BERT。语料原文一律只落盘。
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import (LABEL_ORDER, OUT_DIR, REPORTS_DIR, Progress, Signals, apply_guard,  # noqa: E402
                    count_lines, decide, existing_line_nos, load_config, pct, read_lines, win_ascii)
from langcheck import LangChecker  # noqa: E402
from names import NameSpotter, build_case_stats  # noqa: E402
from rules import Lexicon  # noqa: E402

NER_KIND = {"per": "ner_per", "loc": "ner_loc", "misc": "ner_misc"}
COLS = ["line_no", "scored", *[f"p:{x}" for x in LABEL_ORDER], "ner_per", "ner_loc", "ner_misc", "lid"]


# ---------------------------------------------------------------- 工件路径

def stem_of(inp: Path) -> str:
    return inp.stem


def scores_path(inp: Path) -> Path:
    return OUT_DIR / f"{stem_of(inp)}.scores.tsv"


def guard_path(inp: Path) -> Path:
    return OUT_DIR / f"{stem_of(inp)}.guard.tsv"


def _csv(xs) -> str:
    return ",".join(str(x).replace("\t", " ") for x in xs if x)


def read_cache(path: Path) -> dict[int, tuple[dict[str, float], dict[str, list[str]], str]]:
    """line_no -> (概率, {per/loc/misc: 表面词}, 语言识别结果)"""
    out: dict[int, tuple[dict[str, float], dict[str, list[str]], str]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            if raw.startswith("#") or not raw.strip():
                continue
            p = raw.rstrip("\n").split("\t")
            if len(p) < 9 or not p[0].isdigit():
                continue
            probs = {}
            for lab, v in zip(LABEL_ORDER, p[2:2 + len(LABEL_ORDER)]):
                if v not in ("", "-"):
                    try:
                        probs[lab] = float(v)
                    except ValueError:
                        pass
            ents = {k: [x for x in p[i].split(",") if x] for k, i in (("per", 9), ("loc", 10), ("misc", 11))}
            lid = p[12].strip() if len(p) > 12 else ""
            out[int(p[0])] = (probs if p[1] == "1" else {}, ents, lid)
    return out


def read_guard(path: Path) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            p = raw.rstrip("\n").split("\t")
            if not p or not p[0].isdigit():
                continue
            out[int(p[0])] = {"safety": p[1] if len(p) > 1 else "", "categories": p[2] if len(p) > 2 else ""}
    return out


# ---------------------------------------------------------------- 引擎

def build_engines(inp: Path, cfg: dict, args, need_ner: bool = False):
    lex = Lexicon(substring_min_len=int(cfg["rules"]["substring_min_len"]),
                  obfuscation=bool(cfg["rules"].get("obfuscation", True)))
    lang = LangChecker(cfg)
    stats = capmid = None
    if not args.no_case_stats:
        cap = args.case_cap or int(cfg["names"].get("case_stats_cap", 0))
        t0 = time.time()
        stats, capmid = build_case_stats((t for _, t in read_lines(inp)), cap=cap)
        print(f"[L5] 语料统计 {time.time() - t0:.0f}s: 小写 {len(stats)} 形(同形词降级), "
              f"句中大写 {len(capmid)} 形(专名证据)")
    sp = NameSpotter(cfg, threads=args.threads, use_ner=need_ner, case_stats=stats, cap_stats=capmid)
    print("[L1]", ", ".join(lex._loaded_from) or "(词表空!)", lex.stats, "忽略:", lex.skipped)
    print("[L4]", lang.meta)
    print("[L5]", sp.meta)
    return lex, lang, sp


def signals_of(lex: Lexicon, lang: LangChecker, sp: NameSpotter, line: str,
               cached: tuple[dict[str, float], dict[str, list[str]], str] | None,
               cfg: dict) -> tuple[Signals, dict]:
    probs, ents, lid = cached or ({}, {"per": [], "loc": [], "misc": []}, None)
    r1 = lex.check(line)
    rl = lang.check(line, lid=lid)
    rn = sp.rules_only_check(line)
    for k in ("per", "loc", "misc"):
        getattr(rn, k).extend(ents.get(k, []))
    strong = set(cfg["names"]["strong"])
    weak = set(cfg["names"]["weak"])
    s, w = rn.kinds(strong, weak)
    sig = Signals(l1_cats=sorted(r1.cats), probs=probs, lang=sorted(rl.flags),
                  name_kinds=list(dict.fromkeys(s + w)), scored=bool(probs))
    detail = {"l1_matches": _csv(r1.matches[:6]), "lang_odd": _csv(rl.odd[:4]),
              "entities": _csv(rn.all_entities), "ner": _csv([NER_KIND[k] for k in ("per", "loc", "misc") if ents.get(k)])}
    return sig, detail


# ---------------------------------------------------------------- 子命令

def cmd_stats(inp: Path, args, cfg: dict) -> int:
    n = chars = words = blank = nonascii = dup = 0
    seen: set[str] = set()
    lens: list[int] = []
    for _, line in read_lines(inp):
        if not line.strip():
            blank += 1
            continue
        n += 1
        chars += len(line)
        words += len(line.split())
        lens.append(len(line))
        k = line.strip().lower()
        dup += k in seen
        seen.add(k)
        nonascii += any(ord(c) > 127 for c in line)
    a = np.array(lens)
    print(f"[file ] {inp}")
    print(f"[lines] total={n + blank} nonblank={n} blank={blank} unique={len(seen)} dup={dup}")
    print(f"[text ] words={words} chars={chars} avg_words/line={words / max(n, 1):.1f}")
    print(f"[chars] min={a.min()} p50={int(np.percentile(a, 50))} p95={int(np.percentile(a, 95))} "
          f"p99={int(np.percentile(a, 99))} max={a.max()}")
    print(f"[ascii] 含非 ASCII 的行 = {nonascii} ({pct(nonascii, n)})")
    return 0


def _lex_pass(inp: Path, cfg: dict, args, engines):
    lex, lang, sp = engines
    strong_lang = set(cfg["language"]["strong_flags"])
    strong_names = set(cfg["names"]["strong"])
    n = kill_lang = kill_name = kill_both = l1 = 0
    t0 = time.time()
    pg = Progress(count_lines(inp), "lex", every=15)
    for _, line in read_lines(inp):
        if not line.strip():
            continue
        n += 1
        r1 = lex.check(line)
        rl = lang.check(line)
        s, _w = sp.rules_only_check(line).kinds(strong_names, set(cfg["names"]["weak"]))
        lk = bool(strong_lang & set(rl.flags))
        l1 += bool(r1.hit)
        kill_lang += lk
        kill_name += bool(s)
        kill_both += (lk and bool(s))
        pg.tick()
    return {"rows": n, "l1_hits": l1, "lang_hits": kill_lang, "name_hits": kill_name, "both": kill_both,
            "seconds": round(time.time() - t0, 1)}


def cmd_lex(inp: Path, args, cfg: dict) -> int:
    engines = build_engines(inp, cfg, args, need_ner=False)
    st = _lex_pass(inp, cfg, args, engines)
    st["input"] = str(inp)
    common.json_dump(st, REPORTS_DIR / f"{stem_of(inp)}.lex_preview.json")
    print(f"\n[lex] {st['rows']} 行 {st['seconds']}s")
    print(f"  L1 词表命中   {st['l1_hits']:>7} ({pct(st['l1_hits'], st['rows'])})")
    print(f"  L4 语言强判   {st['lang_hits']:>7} ({pct(st['lang_hits'], st['rows'])})")
    print(f"  L5 专名强判   {st['name_hits']:>7} ({pct(st['name_hits'], st['rows'])})")
    print(f"  L4∩L5        {st['both']:>7}")
    return 0


def cmd_score(inp: Path, args, cfg: dict) -> int:
    t0 = time.time()
    engines = build_engines(inp, cfg, args, need_ner=not args.no_ner)   # score 必须带 NER
    sp = engines[2]
    lang = engines[1]
    scorer = None
    perm = None
    if not args.no_toxicity:
        from toxicity import ToxicityScorer
        scorer = ToxicityScorer(max_len=int(cfg["rules"].get("max_len_tokens", 96)), threads=args.threads)
        print("[L2]", scorer.meta["onnx"], "| labels:", ",".join(scorer.labels), "| multilabel:", scorer.meta["multilabel"])
        if scorer.labels != LABEL_ORDER:
            perm = [scorer.labels.index(l) if l in scorer.labels else -1 for l in LABEL_ORDER]
            print("[L2] 标签按名对齐:", {LABEL_ORDER[i]: scorer.labels[j] for i, j in enumerate(perm) if j >= 0})

    lines = [(ln, t) for ln, t in read_lines(inp) if t.strip()]
    if args.limit:
        lines = lines[:args.limit]
    if args.fast:
        # 只在"名单/阈值已经定稿"时用: 词法层已删的行不跑模型, 省时间, 但之后改名单要重跑
        _lex, lang, sp = engines
        sflag, snames = set(cfg["language"]["strong_flags"]), set(cfg["names"]["strong"])
        keep = []
        for ln, t in lines:
            s, _w = sp.rules_only_check(t).kinds(snames, set(cfg["names"]["weak"]))
            if not (sflag & set(lang.check(t).flags)) and not s:
                keep.append((ln, t))
        print(f"[fast] 跳过词法层已删 {len(lines) - len(keep)} 行")
        lines = keep
    print(f"[score] {len(lines)} 行进模型层 (L2 + NER)")

    out = scores_path(inp)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    pg = Progress(len(lines), "score", every=15)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("#v4\t" + "\t".join(COLS) + "\n")
        for i in range(0, len(lines), args.batch):
            chunk = lines[i:i + args.batch]
            texts = [t for _, t in chunk]
            probs = scorer.score(texts) if scorer else np.zeros((len(texts), len(LABEL_ORDER)), np.float32)
            if perm is not None:
                probs = np.stack([probs[:, p] if p >= 0 else np.zeros(len(texts), np.float32)
                                  for p in perm], axis=1).astype(np.float32)
            nres = sp.check_batch(texts) if not args.no_ner else [sp.rules_only_check(t) for t in texts]
            lids = [lang.detect_tag(t) for t in texts]
            for (ln, _t), pv, rn, lid in zip(chunk, probs, nres, lids):
                f.write("\t".join([str(ln), "1", *[f"{float(x):.4f}" for x in pv],
                                   _csv(rn.per), _csv(rn.loc), _csv(rn.misc), lid]) + "\n")
            n += len(chunk)
            pg.tick(len(chunk))

    print(f"[score] -> {out.relative_to(common.ROOT)}  ({time.time() - t0:.0f}s)")
    return cmd_summary(inp, args, cfg, t0)


def cmd_summary(inp: Path, args, cfg: dict, t0: float) -> int:
    cache = read_cache(scores_path(inp))
    P = np.array([[cache[k][0].get(l, 0.0) for l in LABEL_ORDER] for k in sorted(cache)], dtype=np.float32)
    if P.size == 0:
        P = np.zeros((1, len(LABEL_ORDER)), np.float32)
    hist = {lab: [int(x) for x in np.histogram(P[:, j], bins=10, range=(0, 1))[0]]
            for j, lab in enumerate(LABEL_ORDER)}
    pctl = {lab: [round(float(np.percentile(P[:, j], q)), 4) for q in (50, 90, 95, 99, 99.9, 100)]
            for j, lab in enumerate(LABEL_ORDER)}
    over = {lab: int((P[:, j] >= cfg["labels"][lab]["reject"]).sum()) for j, lab in enumerate(LABEL_ORDER)}
    gray = {lab: int(((P[:, j] >= cfg["labels"][lab]["gray"]) & (P[:, j] < cfg["labels"][lab]["reject"])).sum())
            for j, lab in enumerate(LABEL_ORDER)}
    ner_n = {"per": 0, "loc": 0, "misc": 0}
    for _p, ents, _lid in cache.values():
        for k in ner_n:
            ner_n[k] += bool(ents.get(k))
    rep = {"input": str(inp), "rows": int(P.shape[0]), "seconds": round(time.time() - t0, 1),
           "score_hist_10bins": hist, "score_percentiles": pctl,
           "rows_over_reject": over, "rows_in_gray": gray, "ner_rows": ner_n,
           "thresholds_snapshot": cfg["labels"]}
    common.json_dump(rep, REPORTS_DIR / f"{stem_of(inp)}.score_summary.json")
    print("[L2] 超 reject 阈值:", over)
    print("[L2] 灰区行数     :", gray)
    print("[L5] NER 命中行   :", ner_n, f"(占 {pct(sum(ner_n.values()), P.shape[0])} 粗略)")
    print(f"[report] {REPORTS_DIR / (stem_of(inp) + '.score_summary.json')}")
    return 0


def cmd_discover(inp: Path, args, cfg: dict) -> int:
    engines = build_engines(inp, cfg, args, need_ner=False)
    sp = engines[2]
    phrases: Counter[str] = Counter()
    uncommon: Counter[str] = Counter()
    positional: Counter[str] = Counter()
    common_mid: Counter[str] = Counter()
    total = 0
    contr = re.compile(r"[a-z]+(['’](m|re|ve|ll|d|s|t))?$")
    for _, line in read_lines(inp):
        if not line.strip():
            continue
        total += 1
        r = sp.rules_only_check(line)
        for ph in r.capseq:
            phrases[ph.lower()] += 1
        for pos_flag, t in [(1, x) for x in r.address + r.honorific + r.vocative] + [(0, x) for x in r.midcap]:
            w = t.lower().strip("'’")
            if len(w) < 3 or (contr.match(w) and "'" in t) or w in {"okay", "alright", "hello", "yeah", "hey", "well"}:
                continue
            if w not in sp.vocab:
                uncommon[w] += 1
            elif pos_flag:
                positional[w] += 1
            else:
                common_mid[w] += 1
    out = REPORTS_DIR / f"{stem_of(inp)}.name_candidates.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# 专名候选。确认后复制进 config/wordlists/names.txt 或 places.txt\n")
        f.write("# phrase=连续大写短语 uncommon=不在常用英文词表 positional=常用词但在称呼/呼格位\n")
        f.write("#kind\tsurface\tcount\n")
        for k, ctr, n in (("phrase", phrases, 500), ("uncommon", uncommon, 500),
                          ("positional", positional, 300), ("common_mid", common_mid, 150)):
            for w, c in ctr.most_common(n):
                f.write(f"{k}\t{w}\t{c}\n")
    print(f"[discover] {total} 行 -> 短语 {len(phrases)} / 生僻 {len(uncommon)} / "
          f"称呼位 {len(positional)} / 句中 {len(common_mid)}")
    print(f"[list] {out.relative_to(common.ROOT)}")
    return 0


def cmd_review(inp: Path, args, cfg: dict) -> int:
    engines = build_engines(inp, cfg, args, need_ner=False)
    cache = read_cache(scores_path(inp))
    if not cache:
        raise SystemExit("没有 scores.tsv, 先跑 score")
    ids: list[int] = []
    why: Counter[str] = Counter()
    lines: dict[int, str] = {}
    for ln, line in read_lines(inp):
        if not line.strip():
            continue
        sig, _d = signals_of(*engines, line, cache.get(ln), cfg)
        v = decide(sig, cfg)
        if v.decision == "REVIEW" and v.guard:
            ids.append(ln)
            why[v.stage] += 1
            lines[ln] = line
    print(f"[L3] 待复核 {len(ids)} 行  {dict(why)}")
    if args.dry_run:
        est = len(ids) * args.assume_secs
        print(f"[dry-run] 按 {args.assume_secs:.1f}s/行 估算 {est / 3600:.1f} 小时 (单线程 CPU, 8B Q4)")
        return 0
    from guard import GuardClient, GuardError
    g = GuardClient(cfg)
    try:
        g.ensure()
    except GuardError as e:
        print("[L3] 未就绪:\n  " + str(e).replace("\n", "\n  "))
        return 2
    have = existing_line_nos(guard_path(inp)) if args.resume else set()
    todo = [i for i in ids if i not in have]
    print(f"[L3] 本轮 {len(todo)} 行 (已复核 {len(have)})  model={g.model}")
    t0 = time.time()
    n = 0
    pg = Progress(len(todo), "guard", every=20)
    with open(guard_path(inp), "a" if (args.resume and have) else "w", encoding="utf-8", newline="\n") as f:
        if not (args.resume and have):
            f.write("#line_no\tsafety\tcategories\tsecs\n")
        budget = (args.max_minutes * 60) if args.max_minutes else 0
        for ln in todo:
            if args.limit and n >= args.limit:
                break
            if budget and time.time() - t0 > budget:
                print(f"[L3] 到达 --max-minutes={args.max_minutes} 上限, 本轮完成 {n} 行(已 flush)。"
                      f"续跑: 再执行一次带 --resume 的 review")
                break
            txt = lines.get(ln, "")
            if not txt.strip():
                continue
            try:
                d = g.classify(txt)
            except Exception as e:  # noqa: BLE001
                print(f"  [err] line {ln}: {type(e).__name__} {str(e)[:90]}")
                d = {"safety": "error", "categories": "", "secs": 0}
            f.write(f"{ln}\t{d['safety']}\t{d.get('categories', '')}\t{d.get('secs', 0)}\n")
            f.flush()
            n += 1
            pg.tick()
    print(f"[L3] done {n} 行, 均值 {g.elapsed / max(g.calls, 1):.2f}s/行")
    return 0


def cmd_build(inp: Path, args, cfg: dict) -> int:
    t0 = time.time()
    engines = build_engines(inp, cfg, args, need_ner=False)
    cache = read_cache(scores_path(inp))
    if not cache:
        raise SystemExit("没有 scores.tsv, 先跑 score")
    gd = read_guard(guard_path(inp))

    clean_p = OUT_DIR / f"{stem_of(inp)}.clean.txt"
    rej_p = OUT_DIR / f"{stem_of(inp)}.rejected.tsv"
    rev_p = OUT_DIR / f"{stem_of(inp)}.review.tsv"
    sus_p = OUT_DIR / f"{stem_of(inp)}.suspect.tsv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = cfg["output"]["rejected_columns"]
    tally: Counter[str] = Counter()
    stage: Counter[str] = Counter()
    label_t: Counter[str] = Counter()
    kinds_t: Counter[str] = Counter()
    guard_t: Counter[str] = Counter()
    n_guard = 0
    seen_pass: set[str] = set()
    n_dup = 0
    pg = Progress(count_lines(inp), "build", every=15)

    with open(clean_p, "w", encoding="utf-8", newline="\n") as fc, \
            open(rej_p, "w", encoding="utf-8", newline="\n") as fr, \
            open(rev_p, "w", encoding="utf-8", newline="\n") as fv, \
            open(sus_p, "w", encoding="utf-8", newline="\n") as fs:
        fr.write("#" + "\t".join(cols) + "\n")
        fv.write("#" + "\t".join(cols) + "\n")
        fs.write("#" + "\t".join(cols) + "\n")
        for ln, line in read_lines(inp):
            if not line.strip():
                continue
            sig, det = signals_of(*engines, line, cache.get(ln), cfg)
            v = decide(sig, cfg)
            ginfo = gd.get(ln)
            if ginfo and v.guard:
                gv = apply_guard(ginfo["safety"], ginfo["categories"], cfg)
                guard_t[ginfo["safety"] or "unparsed"] += 1
                n_guard += 1
                v = gv
            for x in sig.lang:
                kinds_t["lang:" + x] += 1
            for x in sig.name_kinds:
                kinds_t["name:" + x] += 1
            label_t.update(v.over)
            stage[f"{v.stage}:{v.reason[:44]}"] += 1
            row = {"line_no": ln, "decision": v.decision, "stage": v.stage,
                   "labels_over": ";".join(v.over), "max_score": f"{v.max_score:.3f}",
                   "l1_categories": ";".join(sig.l1_cats), "lang_flags": ";".join(sig.lang),
                   "name_kinds": ";".join(sig.name_kinds), "ner_types": det["ner"],
                   "l1_matches": det["l1_matches"], "name_entities": det["entities"],
                   "guard_safety": (ginfo or {}).get("safety", ""),
                   "guard_categories": (ginfo or {}).get("categories", ""), "text": line}
            tsv = "\t".join(str(row.get(c, "")).replace("\t", " ") for c in cols)
            if v.decision == "PASS":
                if args.dedupe:
                    k = line.strip().lower()
                    if k in seen_pass:
                        n_dup += 1
                        tally["DUP"] += 1
                        continue
                    seen_pass.add(k)
                fc.write(line + "\n")
                if v.stage == "suspect":
                    fs.write(tsv + "\n")
            elif v.decision == "REJECT":
                fr.write(tsv + "\n")
            else:
                if args.on_review == "keep":
                    fc.write(line + "\n")
                fv.write(tsv + "\n")
            tally[v.decision] += 1
            pg.tick()

    total = sum(tally.values())
    rep = {"input": str(inp), "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "seconds": round(time.time() - t0, 1), "rows": total,
           "guard_model": cfg["guard"]["model"], "guard_rows_used": n_guard, "on_review": args.on_review,
           "counts": {k: tally.get(k, 0) for k in ("PASS", "REJECT", "REVIEW")},
           "rates": {k: pct(tally.get(k, 0), total) for k in ("PASS", "REJECT", "REVIEW")},
           "stages": dict(stage.most_common(50)), "labels_over": dict(label_t),
           "flag_kinds": dict(kinds_t.most_common(40)), "guard_safety": dict(guard_t),
           "config": {"labels": cfg["labels"], "language": cfg["language"], "names": cfg["names"]},
           "artifacts": {"clean": str(clean_p.relative_to(common.ROOT)),
                         "rejected": str(rej_p.relative_to(common.ROOT)),
                         "review": str(rev_p.relative_to(common.ROOT)),
                         "suspect": str(sus_p.relative_to(common.ROOT))}}
    rep["deduped"] = n_dup
    rep["dedupe_flag"] = bool(args.dedupe)
    common.json_dump(rep, REPORTS_DIR / f"{stem_of(inp)}.report.json")
    write_md(rep, REPORTS_DIR / f"{stem_of(inp)}.report.md", inp)
    print(f"\n[build] total={total}  PASS={rep['counts']['PASS']} ({rep['rates']['PASS']})  "
          f"REJECT={rep['counts']['REJECT']} ({rep['rates']['REJECT']})  "
          f"REVIEW={rep['counts']['REVIEW']} ({rep['rates']['REVIEW']})   {rep['seconds']}s")
    print("[build] 判据 top:")
    for k, c in stage.most_common(12):
        print(f"     {c:>7}  {k}")
    if guard_t:
        print("[build] L3:", dict(guard_t))
    print(f"[out] {clean_p.relative_to(common.ROOT)}\n[out] {rej_p.relative_to(common.ROOT)}\n"
          f"[out] {rev_p.relative_to(common.ROOT)}\n[report] {REPORTS_DIR / (stem_of(inp) + '.report.md')}")
    print("[note] rejected/review.tsv 含语料原文, 本地抽查用, 不要贴进对话")
    return 0


def write_md(rep: dict, path: Path, inp: Path) -> None:
    import json as _json
    L = [f"# 语料适宜性过滤报告 — {inp.name}", ""]
    L += [f"- 时间: {rep['generated']}  (build 耗时 {rep['seconds']}s)",
          f"- 行数: {rep['rows']}", f"- L3: {rep['guard_model']} (复核 {rep['guard_rows_used']} 行)",
          f"- REVIEW 处理: on_review={rep['on_review']}", "", "## 结果", "",
          "| 判定 | 行数 | 占比 |", "|---|---:|---:|"]
    for k in ("PASS", "REJECT", "REVIEW"):
        L.append(f"| {k} | {rep['counts'][k]} | {rep['rates'][k]} |")
    for title, key in (("判据分布", "stages"), ("超阈值标签", "labels_over"),
                       ("L4/L5 证据种类", "flag_kinds"), ("L3 结论", "guard_safety")):
        if rep[key]:
            L += ["", f"## {title}", "", "| 项 | 行数 |", "|---|---:|"]
            L += [f"| {k} | {c} |" for k, c in sorted(rep[key].items(), key=lambda x: -x[1])[:30]]
    L += ["", "## 阈值", "", "```json",
          _json.dumps({"labels": rep["config"]["labels"], "language": rep["config"]["language"],
                       "names": rep["config"]["names"]}, ensure_ascii=False, indent=2), "```"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- main

def main() -> int:
    win_ascii()
    ap = argparse.ArgumentParser(description="5-layer corpus filter")
    ap.add_argument("cmd", choices=["stats", "lex", "discover", "score", "summary", "review", "build", "pipeline"])
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-c", "--config", default=None)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=10000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--assume-secs", type=float, default=2.5)
    ap.add_argument("--max-minutes", type=float, default=0, help="review 的墙钟上限, 0=不限; 配合 --resume 续跑")
    ap.add_argument("--fast", action="store_true", help="score 跳过词法层已删行(改名单后需重跑才补分数)")
    ap.add_argument("--no-ner", action="store_true")
    ap.add_argument("--no-toxicity", action="store_true")
    ap.add_argument("--no-case-stats", action="store_true")
    ap.add_argument("--case-cap", type=int, default=0)
    ap.add_argument("--on-review", choices=["drop", "keep"], default="drop")
    ap.add_argument("--dedupe", action="store_true", help="clean.txt 内去重(保留首次出现)")
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        print(f"[err] 找不到输入: {inp}")
        return 1
    cfg = load_config(args.config)
    if args.cmd == "stats":
        return cmd_stats(inp, args, cfg)
    if args.cmd == "lex":
        return cmd_lex(inp, args, cfg)
    if args.cmd == "discover":
        return cmd_discover(inp, args, cfg)
    if args.cmd == "score":
        return cmd_score(inp, args, cfg)
    if args.cmd == "summary":
        return cmd_summary(inp, args, cfg, time.time())
    if args.cmd == "review":
        return cmd_review(inp, args, cfg)
    if args.cmd == "build":
        return cmd_build(inp, args, cfg)
    rc = cmd_score(inp, args, cfg)
    if rc == 0:
        try:
            cmd_review(inp, args, cfg)
        except SystemExit as e:
            print("[L3] skip:", e)
    return cmd_build(inp, args, cfg)


if __name__ == "__main__":
    sys.exit(main())
