# 管线细节与踩坑记录

来自上一轮实跑(106,568 行对白语料,样本见 `runs/`,产物与分数缓存在 `out/`、`reports/`)的经验,
写脚本时已固化进代码,不要改回去。**管线本身与语料无关,任何"一行一句英文"的 TXT 都按同样流程处理。**

## 设计原则与删留策略

1. **内容识别与内容清洗分离,中间隔规则引擎**:不让通用对话模型读整段原始语料再判断——
   输入本身就会触发模型/API 安全限制导致中断,且结果不可复现。层级:规则层 → 分类模型层(只分类,
   不生成)→ Guard 模型语义复核(只跑边界),通用对话模型永远不做逐行判定。
2. **分类模型逐标签输出概率**:multilingual-toxicity-small 的 7 标签
   (toxicity/severe_toxicity/obscene/sexual_explicit/insult/threat/identity_attack),
   Qwen3Guard 输出 SAFE / CONTROVERSIAL / UNSAFE 三级。阈值都放在 `config/thresholds.json`。
3. **删留策略**(英语学习语料口径):普通口语保留;轻度脏话、严重脏话、性暗示、露骨色情、
   性相关普通词汇、歧视性侮辱、暴力威胁**一律整行删除**。
4. **不通过编码、拆词等方式绕过任何平台的安全审核**;全部审核在本机模型完成。
5. **反向自检是交付门槛**:清洗产物再喂一遍各层(`audit_clean.py`),各层残留必须为 0。

## 缓存边界(重要)

| 层           | 内容                                  | 跑在哪       | 是否缓存                               |
| ------------ | ------------------------------------- | ------------ | -------------------------------------- |
| L3 词表      | 开源词表 + 变形还原                   | `build` 现场 | 否(~10k 行/秒)                         |
| L2 词典/语言 | 词典覆盖 / 字符集 / langdetect        | `build` 现场 | langdetect 结果进 scores.tsv 的 lid 列 |
| L1 专名规则  | 名单 / 称谓 / 呼格 / 连续大写         | `build` 现场 | 否                                     |
| L4 毒性分类  | multilingual-toxicity-small 量化 ONNX | `score`      | ✅ scores.tsv                          |
| L5 NER       | bert-base-NER ONNX                    | `score`      | ✅ scores.tsv                          |
| L6 Guard     | Qwen3Guard-8B (ollama)                | `review`     | ✅ guard.tsv                           |

**只有模型输出进 scores.tsv。** 改名单、调阈值 → 只重跑 `build`(106k 行约 20 秒);
换模型或改 `max_len` 才需要重跑 `score`(约 40 分钟)。
精选层(`select_sentences.py`)只读 clean.txt + grades.tsv + suspect.tsv,无模型计算,
60k 行全程约 3 秒,改配额/阈值直接重跑即可。

## 判定矩阵

| 条件                                                     | 结果                  |
| -------------------------------------------------------- | --------------------- |
| L1 强证据(名单/呼格/NER per/loc)                         | REJECT                |
| L2 强证据(nonlatin/diacritic/langid+佐证/词典外词≥2)     | REJECT                |
| L3 命中 且 L4 峰值 ≥ reject                              | REJECT(定案)          |
| L4 任一标签 ≥ reject 阈值                                | REJECT(定案)          |
| L3 命中但 L4 沉默(峰值 < `conflict.l1_hit_l2_max_below`) | 送 L6(可能误杀)       |
| L4 落在 [gray, reject) 灰区                              | 送 L6(边界语义)       |
| L2 弱证据仅 `langid_weak`                                | PASS,抄入 suspect.tsv |
| 其余                                                     | PASS                  |

L6 结论映射在 `thresholds.json` 的 `guard.map`:`unsafe/controversial→reject / safe→pass / 解析失败→review`。

## 判定取舍(踩过的坑,别改回去)

1. **开源脏词表混入 ISO 语言码**:`naughty-words` 按语言分文件,`no`(挪威语)、`it`(意大利语)、
   `hi`(印地语)、`bad`、`am` 因此进了词表——含 "it" 的 11,770 行会被误删。
   `fetch_wordlists.py` 已从语言文件名自动收集代码集剔除;剩余同形词靠语料实证
   (高频 + 常用英文词 + 仅单源收录)写进 `auto_allow.txt` 放行,删某行即恢复判定。
2. **词典不能反推"不是专名"**:`English-Valid-Words`、npm `english-words` 都收录大量人名地名
   (`michael`、`daniels`、`vespucci`)。L1 用 `english_common.txt`(常用词表),并要求
   "句中也大写过"这类语料证据;`ambiguous_lower_min` 用词频防误杀。
3. **langdetect 在 5–8 词短句上不可靠**:实测 93% 的非英语判定无任何佐证,还检出威尔士语/
   索马里语这种不可能出现的语言。`langid` 必须有 `nonlatin/diacritic/unknown` 佐证才算强判据,
   否则降级 `langid_weak` 保留并记入 suspect.tsv。
4. **句首大写 ≠ 名字**:"Okay,"、"Jesus," 这类感叹语一度误删 2 万行。`address`(呼格)需要
   名单命中 / 句中大写证据 / 不在词典 三者之一。
5. **重写词表脚本时别丢多词短语**:脏词 TOKEN_RE 不允许空格会把 403 条短语整批丢掉;
   多词条目单独存 `phrases.auto.txt`。
6. **NER 开关**:建引擎时 `need_ner` 写死 False 会让 L5 整层空转(命中全 0)。
7. **后台执行进度**:脚本入口都调 `common.win_ascii()` 强制行缓冲;自己重定向时**不要接
   `tail`/`grep` 管道**(EOF 才吐数据),要落盘就 `> log.txt` 再 `tail -f log.txt`,或 `python -u`。

## 环境备忘(本机 Windows,无 GPU)

- 依赖装独立 venv(系统 python 的 pip 因 `markdown-it.exe` 残留报 WinError 2):
  ```bash
  python -m venv .venv
  .venv/Scripts/python.exe -m pip install -i https://mirrors.aliyun.com/pypi/simple/ \
      "transformers>=4.48,<5" "tokenizers>=0.20" huggingface_hub onnxruntime numpy tqdm langdetect
  ```
  只用 ONNX + tokenizer,**不装 torch**。
- `huggingface.co` 直连超时;`hf-mirror.com` 可用但 0.2–0.9 MB/s(下载脚本支持断点续传);
  GitHub/jsdelivr 被 reset;pip 用 `mirrors.aliyun.com` 或 `mirror.nju.edu.cn`(清华 403);
  npm 用 `registry.npmmirror.com`。
- `huggingface_hub` 自带下载器在 hf-mirror 上因主机校验失败,`fetch_models.py` 已改为
  curl 直取 `resolve/main/...`。
- 纯 CPU 12 核 32GB(空闲 ~18GB)→ 8B bf16 放不下,Qwen3Guard 用 **Q4_K_M GGUF ≈5GB 交给
  ollama**;实测 L4 212 行/秒、score 全链路 ~40 行/秒、L6 复核 0.80 秒/行 → L6 只跑冲突+灰区。
- 模型权重已就位:技能根目录 `models/`(约 5.4GB);换机器时用 `FILTER_MODELS_DIR` 指向已有
  权重目录即可,避免重新下载(hf-mirror 很慢)。ollama 侧 `qwen3guard-8b` 已注册,重装系统后
  需 `setup_guard.py` 重建。
- 控制台是 GBK:脚本 stdout 统一 ASCII + `backslashreplace`。

## 长任务控制

- `review` 支持 `--resume`(guard.tsv 逐行 flush)与 `--max-minutes N`(到时自停,下次续跑)。
- 全量跑 L6 前先 `review --dry-run` 看行数,再决定要不要 `--max-minutes` 分批。
