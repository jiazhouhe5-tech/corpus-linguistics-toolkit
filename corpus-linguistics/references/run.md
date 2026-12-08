# 采集、配置与数据结构

在研究目录中写 UTF-8 JSON，使用 Python 3.10 或更新版。也可直接给脚本一个公开网址，用默认小样范围采集。

```powershell
python scripts/run.py "https://example.org/news/" --out results/pilot
python scripts/run.py study.json --out results/study-01
```

配置示例中的 URL/path 和节点词需替换为真实来源。相对路径以配置文件所在目录为基准。

```json
{
  "profile": "compare",
  "language": "de",
  "sources": [
    {"group": "A", "urls": ["https://example.org/news/"], "path_prefix": "/news/"},
    {"group": "B", "path": "corpus_b.xlsx", "sheet": "原始语料",
     "columns": {"text": "正文", "url": "链接", "title": "标题", "date": "发布日期"}}
  ],
  "include_any": ["Umweltschutz", "Klima"],
  "start": "2025-01-01",
  "end": "2025-12-31",
  "modules": ["ngrams", "collocations", "lexical"],
  "stopwords": {"de": ["mehr", "dpa"]},
  "nodes": ["Klima"],
  "minimum_frequency": 3,
  "crawl": {"max_documents": 30, "max_pages": 90, "delay_seconds": 1.0},
  "statistics": {"metric": "mattr", "test": "welch", "groups": ["A", "B"]}
}
```

- 默认支持 TXT 文件或只包含 TXT 语料的目录、CSV、JSONL、XLSX。CSV/XLSX/JSONL 一行一分析单位，规范字段为 `text, title, url, date, language, group, doc_id, pair_id, src, ref`。翻译模式中 `text` 是待评译文，`src` 为同一行的原文，`ref` 为人工参考译文。表头可用 `columns` 做映射。TXT 默认一文件一篇。多文档拼接 TXT 先按原始分隔约定拆开并补回 URL 或行号。短文本可在配置里降低 `min_chars`，默认本地 1，网页 120。短且容易误判语言的正文要人工审查。
- `modules` 省略时走预设。设置 `auto` 时使用预设基础模块，加上明确指定的 `nodes`、`patterns` 和满足输入的 COMET 条件。研究问题路由由使用技能的 Codex 完成，脚本按已确定的配置运行。显式传 `[]` 可只清洗与导出。仅输入 URL 时默认 `collect`。
- 网站先用公开页面和 robots 检查。脚本支持文章、静态分页链接、RSS/Atom 和 sitemap，可通过 `path_prefix` 限定尝试范围。默认每个网站最多采 20 篇，尝试 60 个候选页，串行延时。URL 日期参数、站点 API、动态搜索、独立 RSS 主机、正文分栏等特殊情况需用公开入口或站点适配。先对照可见页面抽检至少少数候选，查正文完整度、日期、语言及模板噪声。必要时缩窄 `path_prefix`、明确 `article_selector`，或提供下载后整理好的文件。抓取目录受上限、站点规则及缓存影响；按 `audit.csv` 确定实际覆盖情况。
- 安装按需依赖到当前研究环境。Web 小样需 `beautifulsoup4`，建议同时使用 `trafilatura`。可加 `langid` 做网页语言核验。列出 `language` 时优先匹配页面语言与正文语言证据；缺少证据时暂挂人工检查。XLSX 需 `openpyxl`，中文需 `jieba`，EN/DE 默认词表用 `scikit-learn` 的英文停词与 spaCy 的德文停词，均可叠加研究停词。SciPy 负责检验，Welch ANOVA 需 SciPy 1.16 或更新。主题模块使用 `bertopic plotly sentence-transformers` 与模型权重。单语语料也可设 `topic_embedding_backend: "tfidf_svd"`，沿用以词项构造向量的途径。情感模块按语言使用 `textblob`、`snownlp`、`germansentiment` 或 `transformers`。COMET 用 `unbabel-comet` 和模型权重，按其模型卡完成许可与缓存。
- `output` 下保留正文与元数据的 `corpus.jsonl`、供浏览的 `corpus.txt`、候选日志 `audit.csv`，以及 `run.json`。配置 `export_xlsx: true` 可选导出 Excel。数值表与例证 CSV 使用 UTF-8 BOM；同一 `doc_id` 回链，`start/end` 为清洗后正文的 Python 字符区间（左闭右开）。`run.json` 也记录模块状态；模块跳过或失败后仍可检查其他产物。重新运行时创建独立目录。交付给读者前，把解读补写进报告，程序表保留供核验。

公开采集库参考 [Trafilatura 正文提取](https://trafilatura.readthedocs.io/en/latest/extraction-overview.html)。
