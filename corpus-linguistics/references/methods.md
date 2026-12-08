# 指标、统计与图表

## 短语、主题和语言

- **自定义构式**。`patterns` 用名称映射到 Python 正则表达式。正则直接匹配保留标点的正文，候选标为待复核。例如 JSON 配置可写 `{"nominalization_of":"\\b[A-Za-z]+(?:tion|sion|ment|ance|ence|ing)s?[ \\t]+of\\b"}`。核对正则的词尾、复数、边界和文本截断，输出保留、排除、待讨论及理由。报告每千词的候选/确认频次和假阳性例子；若需检验，从人工确认表聚合为每独立单位指标。

- **二连词/三连词**。同一句内在未删词 token 序列中计数。可排除全停词及停词开头或结尾的窗口，内部停词保留；链接、数字、德语复合词、中文分词词典和词形归并按研究问题记录。分组报告原始次数、文档数和每万词项频率，并给出原文邻域。跨组用 `ngrams_contrast.csv`，该表对各组榜单合并后的每项重列所有组的实际频数，包括零。频率同时可按每万合格窗口作敏感性比较，注明分母。
- **TextRank / Kollokation**。TextRank 用窗口共现图的 PageRank 给关键词排序，分数是图排名而非跨组统计效应。Kollokation 的 `nodes` 是词节点；默认不指定则从跨组高文档覆盖的实词中取候选，研究有明确概念时请指定。单句内 ±`window`（默认 4）按有向 token 对建机会表。报告观察频数、期望及 PMI，低频可推高 PMI，再看文档分布和 KWIC；有需要时补 logDice 或 log-ratio。共现位置存在相关性，词对机会表的数值用于关联排序。
- **BERTopic**。嵌入用整洁正文，主题词向量化时再过滤停词。按实际分析单位和嵌入模型截断长度分段并保留母文档 ID；长新闻默认先检查模型最大 token 数。设置 `topic_model` 为多语模型 ID 或本地路径，`min_topic_size`、`seed` 可回放。按组汇总文档数、组内主题份额，列出 `-1` 噪声。层级图反映聚类合并关系；热力图记录余弦相似度及表示空间；主题关键词图显示 c-TF-IDF 权重；分组柱状图显示文档比例。专题结果根据原文证据命名，检查主题合并、随机种子与离群值影响。模型只有一个有效主题时应记录图形不成立。〔[BERTopic 官方可视化文档](https://maartengr.github.io/BERTopic/getting_started/visualization/visualize_topics.html)〕
- **情感**。英语 TextBlob、中文 SnowNLP、德语 German Sentiment BERT 均为需要在本体裁验证的基线。`genre: "social_media"` 可选择适用语言的 Cardiff 社媒模型；其他领域可指定 `sentiment_model` 和 `sentiment_label_map`。中文三分类记录中性阈值，模型原始分值不跨模型比较。新闻引语需分辨说话者、评价对象、否定和讽刺。需要课堂复现时可另训 TF-IDF/朴素贝叶斯，按文章分组划分，报告基线、混淆矩阵、各类召回与宏 F1。文本长度超过该情感模型输入时按分析目标分段或显式记录截断。〔[TextBlob API](https://textblob.readthedocs.io/en/stable/api_reference.html) · [德语模型](https://huggingface.co/oliverguhr/german-sentiment-bert) · [Cardiff 多语社媒模型](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment)〕

## 词汇、集中度与翻译

- **TTR = types/tokens**，受长度与分词影响，默认用未删停词的 token。MATTR 在固定窗逐步计算 TTR 再取平均，默认 `mattr_window: 50`，短于窗口记缺失。按文档比较须检查各组长度与缺失分布，必要时用定长重抽样等办法。以原句展示重复/替换的词项，对照相近长度或同一源段。
- **HHI = Σ(pᵢ²)**。脚本的 `word_hhi` 是文内词形集中度，全词项为分母。术语研究另以固定的共同概念词表为基础：对每概念的译词变体在该概念下的份额平方求和，再按明示权重聚合，另报未译、误译、匹配次数、术语覆盖率及写法变体。高集中度只表示更集中。
- **COMET** 属翻译质量估计。 `comet_model` 默认 `Unbabel/wmt22-comet-da`，需要源文、待评译文和参考，使用 `comet_qe: true` 时须指定经过验证的无参考 checkpoint。良好对齐后输出逐段、系统均值和逐对差，示例含源文和译文片段。引用级质量解释用人工术语核对、MQM 或经核验的解释性检查。使用相同 checkpoint、切分及语言方向，避免将模型分数当作错误类别。〔[Unbabel COMET](https://github.com/Unbabel/COMET)〕

## 统计决策

| 观察结构 | 检验与报告 |
| --- | --- |
| 两组独立文档，连续指标 | 默认双侧 Welch t；同时给每组 n、均值/SD、差值、95% CI 和效应量。值集中于边界、长尾或被离群值主导时复核，可用合适的重抽样 |
| 同源的两版译文/同一单位前后 | 配对 t 用组间相减后的差。先核查配对和差值分布。用 Wilcoxon 时说明其对差值对称性及零差的处理 |
| 三组以上的独立文档 | 单因素 ANOVA 需方差齐性及合理残差，异方差用 Welch ANOVA，必要时做匹配的事后比较（Tukey 或 Games–Howell）并控制多重比较 |
| 三组以上配对，模型 × 条件，或文档/作者内多段 | 采用重复测量、Friedman 或混合效应模型，必要时按文档/原文聚类重抽样 |
| 两组独立二元事件 | 已定义成文档级 0/1 且各格期望数充足时用双比例 z；稀疏格用 Fisher，配对用 McNemar。均值 z 仅当总体标准差已知或设计明确支持正态近似 |

统计脚本接收 `statistics.metric`（如 `ttr`、`word_hhi`、`mattr`、`sentiment_score`、`comet_score` 或预先构建的文档级指标）、`test` 和 `groups`。检验可选 `welch`、`paired_t`、`wilcoxon`、`anova`、`welch_anova`、`proportions_z`，并输出描述统计。用 `input` 指定外部分析单位表，其中含 `group`、指标列和必要的 `pair_id`。模块不自动把每个词项或每句视为独立样本，编码及独立性由研究设计保证。检查每组样本量、漏配、缺失、效应方向与离群情况；多项检验预设假设族后做 Holm 或 FDR 校正。单因素 ANOVA 是全局检验，不能自行指出哪组不同。输出同时解释效应方向和置信区间，探索性比较应明确。〔[SciPy ANOVA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html)〕
