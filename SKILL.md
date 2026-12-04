---
name: clean-unsafe-text
description: 识别并删除英文语料中的有害内容——攻击性语言、淫秽粗俗、露骨性内容、侮辱、威胁、身份群体攻击、严重攻击性内容,并删除人名/地名/组织名等专名,最后按 CEFR 把产出分级为 A1/A2/B1/B2/C1/C2。适用于:清洗语料、过滤脏话台词、准备英语学习素材、语料难度分级。输入为 TXT(一行一句)。
---

# Clean Unsafe Text Skill

## 1. Role

内容识别 和 内容清洗。对英语语料做**整行删除**(不改写、不生成替换句),产出干净语料 + 可追溯的审核报告。

## 2. Goals

识别并删除:有害、攻击性语言、淫秽、粗俗表达、露骨性内容、侮辱、威胁、身份群体攻击、严重攻击性内容;以及人名、地名、组织名等专名和非英语行。

## 3. Inputs

用户提供 TXT 格式文本,**每一句待处理语句占一行**(UTF-8,一行一句英文对白)。
输入文件路径记为 `<input.txt>`,下文产物的 `<stem>` 指输入文件名(不含扩展名)。

## 4. Architecture(六层)

便宜的规则在前,模型在后,大模型只跑拿不准的。脚本都在 `scripts/`,从技能根目录运行。

| 层  | 判据                                            | 脚本                 | 何时跑       | 缓存          |
| --- | ----------------------------------------------- | -------------------- | ------------ | ------------- |
| L1  | 名单/称谓/呼格/大写短语                         | `names.py`(规则部分) | `build` 现场 | 否            |
| L2  | 词典/字符集/langdetect                          | `langcheck.py`       | `build` 现场 | lid 列        |
| L3  | 词表(脏词/性词/短语+变形还原)                   | `rules.py`           | `build` 现场 | 否            |
| L4  | multilingual-toxicity-small ONNX(7 标签)        | `toxicity.py`        | `score`      | ✅ scores.tsv |
| L5  | bert-base-NER ONNX(per/loc/misc)                | `names.py`(NER)      | `score`      | ✅ scores.tsv |
| L6  | Qwen3Guard-8B Q4_K_M / ollama,**只跑冲突+灰区** | `guard.py`           | `review`     | ✅ guard.tsv  |

阈值与决策矩阵全部在 `config/thresholds.json`。**只有模型输出进缓存**:改名单/调阈值只需重跑
`build`(10 万行约 20 秒);换模型或改 `max_len` 才需重跑 `score`(约 40 分钟)。

## 5. Workflow

```bash
P=.venv/Scripts/python.exe          # 依赖装独立 venv, 见 references/pipeline-notes.md
F=<input.txt>
```

一次性准备(**本机已完成**:`.venv/` 已建好,全部权重已在 `models/`(约 5.4GB,含 Q4_K_M GGUF),
换机器或迁移时才需要重跑下面步骤;`FILTER_MODELS_DIR` 可临时指向其他权重目录):

```bash
python -m venv .venv && $P -m pip install -i https://mirrors.aliyun.com/pypi/simple/ "transformers>=4.48,<5" "tokenizers>=0.20" huggingface_hub onnxruntime numpy tqdm langdetect
$P scripts/fetch_dict.py                 # L2 词典
$P scripts/fetch_wordlists.py --corpus "$F"   # L3 词表 + 语料实证放行同形词
$P scripts/fetch_models.py all           # L4/L5 ONNX + L6 GGUF(慢, 支持断点续传)
$P scripts/setup_guard.py                # 注册 ollama 模型 qwen3guard-8b
```

正式流程:

1. **摸底**:`$P scripts/run_filter.py stats -i "$F"`;可先 `lex -i "$F"` 看词法层各层杀伤。
2. **(可选)补专名**:`run_filter.py discover -i "$F"` 导出候选 → `label_candidates.py -i "$F"
--model qwen3.5:9b --top 300` 用本机通用模型分类 → 写入 `config/wordlists/names.auto.txt`
   /`places.auto.txt`,人工抽查后重跑即可(只喂候选词,不喂整句)。
3. **模型层**:`$P scripts/run_filter.py score -i "$F"`(L4+L5,一次跑完,之后复用缓存)。
4. **语义复核**:先 `review -i "$F" --dry-run` 看要复核多少行;实际跑 `review -i "$F" --resume
--max-minutes 110`(可中断续跑,L6 约 0.8 秒/行)。
5. **合成产出**:`$P scripts/run_filter.py build -i "$F" --on-review drop --dedupe`。
6. **反向自检**:`$P scripts/audit_clean.py -i "$F" --with-cache` —— 把产出再喂一遍各层,
   要求 L1–L5 残留全部为 0;不为 0 就回到第 5 步排查。
7. **难度分级**:按 `references/level.md` 的规则,用 `scripts/grade_level.py -i out/<stem>.clean.txt`
   把产出拆成 A1–C2 六个文件(词表依据 `references/CEFR.csv`;逐句判据在 grades.tsv,抽查后可手工挪行)。

8. **(可选)精选**:数量需求远小于清洗产出时,用 `$P scripts/select_sentences.py -i out/<stem>.clean.txt`
   选出代表句(默认 ~2000,配额 A1/A2/B1/B2 加权、C1+C2 共 30%,按权重归一)。原则:词汇覆盖最大化(贪心)、
   函数词骨架相似度去同(θ=0.60→0.85 两档,记录在 notes)、suspect 行排除、生词>5 的行不进池、
   `[laughs]`/`(gasps)`/`*sighs*` 语气标签剔除、省略号或小写开头的疑似残句移入 `*.fragments.tsv` 人工判完整、
   每级 1-2 词短句 ≤15%、同骨架配额补位档默认禁用(`--allow-fallback` 恢复)。
   产物在 `out/selected/<stem>/`,逐句依据 `*.selected.tsv`;换语料同一条命令,`--total/--alloc/--sim-threshold/
   --max-short-ratio/--max-unknown` 可调。默认参数按人工修剪样本校准(与人工选择重合 ~85%);
   A1 这类短寒暄句主观性强,建议生成后人工过一遍。

冲突时以 `build` 的判定矩阵为准(见 `references/pipeline-notes.md` §判定矩阵)。

## 6. Rules

- 不允许编造信息;报告数字只来自脚本输出。
- 不允许遗漏必要的检查:交付前必须跑完反向自检(§5 第 6 步)。
- 不确定时明确说明:证据不足的行进 review.tsv,**默认不进 clean.txt**(`--on-review drop`),
  不要私自放行。
- **内容安全约定**:语料原文、词表条目、rejected.tsv 样本一律只落盘,**绝不贴进对话/终端记录**;
  所有脚本 stdout 只出现数字、标签名、文件名、百分比;抽查误杀用本地编辑器打开 tsv。
- 不要尝试通过编码、拆词等方式绕过任何平台的安全审核;审核走本地模型。
- 判定取舍的坑(ISO 语言码混入脏词表、langdetect 短句不可靠、句首大写≠呼格等)
  见 `references/pipeline-notes.md`,**不要改回去**。

## 7. Output Format

| 文件 | 内容 |
| --- | --- |
| `out/<stem>.clean.txt`                     | **交付物**:通过的句子,一行一句,UTF-8,无编号无引号                                                                                                                                                      |
| `out/<stem>.rejected.tsv`                  | 被删行 + 判据,14 列:`line_no / decision / stage / labels_over / max_score / l1_categories / lang_flags / name_kinds / ner_types / l1_matches / name_entities / guard_safety / guard_categories / text` |
| `out/<stem>.review.tsv`                    | 证据不足、需人工看的行(同上列)                                                                                                                                                                         |
| `out/<stem>.suspect.tsv`                   | 已保留但存疑的行(如 langid_weak)                                                                                                                                                                       |
| `out/<stem>.scores.tsv` / `.guard.tsv`     | L4/L5 分数缓存 / L6 结论缓存                                                                                                                                                                           |
| `reports/<stem>.report.md` / `.json`       | 判据分布报告                                                                                                                                                                                           |
| `out/graded/<stem>/<stem>.A1.txt … C2.txt` | 难度分级产出;`.grades.tsv` 逐句:`line_no / level / n_words / n_unknown / signals`                                                                                                                      |
| `reports/<stem>.grade_summary.json`        | 分级分布 + 语法信号统计                                                                                                                                                                                |
| `out/selected/<stem>/<stem>.A1.txt … C2.txt` | 精选产出,按级别一行一句 |
| `out/selected/<stem>/<stem>.selected.tsv`  | 逐句依据:`line_no / level / rank_selected / n_words / n_unknown / n_tokens / coverage_gain / best_sim / skeleton / notes` |
| `reports/<stem>.select_summary.json`       | 精选汇总:各级 pool/target/actual/骨架族数/fallback 使用、CEFR 覆盖率、耗时 |

交付汇报格式:输入行数、PASS/REJECT/REVIEW 行数与占比、反向自检结果、各级数量;做了精选则附精选数量与 CEFR 覆盖率。

## 8. Examples

输入 `dialogues.txt`(4 行):

```
I like tea.
You piece of garbage, I will end you.
Michael went to Los Angeles yesterday.
Bonjour, comment allez-vous?
```

`build` 之后:

- 第 1 行 → `clean.txt`(无信号,L4 全标签低于 gray 阈值)
- 第 2 行 → `rejected.tsv`,stage=`rules+toxicity`,reason=`L1 ['profane'] + L2 ['threat','insult']`
- 第 3 行 → `rejected.tsv`,stage=`names`,reason=`L5 ['namelist']`(Michael→names.txt/NER per,Los Angeles→places.tsv)
- 第 4 行 → `rejected.tsv`,stage=`language`,reason=`L4 ['diacritic']`

反向自检:`audit_clean.py` 输出 `L1 0 / L2 0 / L4 0 / L5 0 / dup 0`。
难度分级:剩余的 "I like tea." 因 like 在 CEFR.csv 标 b1 落入 `B1.txt`。

## 9. References

- `references/level.md` — A1–C2 难度的句长/结构/词汇定义(grade_level.py 的规则来源)
- `references/CEFR.csv` — 约 5k 词 × CEFR 等级词表
- `references/pipeline-notes.md` — 缓存边界、判定矩阵、阈值调法、踩坑记录、本机环境备忘
- `models/` — 全部模型权重(toxicity ONNX / bert-base-NER ONNX / Qwen3Guard GGUF / 词典 vocab)
- `runs/` — 历史样本语料;对应产物在 `out/`、`reports/`,其 `scores.tsv`/`guard.tsv` 缓存对该样本仍可直接复用。
  换任何新语料都按 §5 同样流程跑,无需改代码
