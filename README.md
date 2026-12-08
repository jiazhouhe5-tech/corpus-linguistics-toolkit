# Corpus Linguistics Toolkit

A Codex skill and Python toolkit for building comparable corpora, selecting analyses and tracing findings to source text. The interview demo applies that workflow to public AI commercialization disclosures.

[Evidence workbook](docs/AI-Disclosure-Evidence.xlsx) · [English interview brief](docs/brief.md) · [90-second walkthrough](docs/walkthrough.mp4) · [Evaluation](docs/evaluation.csv)

![AI commercialization evidence tracker with ServiceNow and UiPath disclosures](docs/preview.png)

## Replay the demo

From a clone, run this command with Python 3.10 or later. It works offline with the standard library. Open `demo-run/index.html` for the interactive report. The prebuilt offline report and workbook are in `docs/`.

```sh
python examples/run_demo.py --out demo-run
```

## What the case shows

ServiceNow reported more than $600 million in FY2025 Now Assist annual contract value. UiPath reported $1.853 billion in company-wide annualized renewal run-rate as of January 31, 2026. The case records product scope and company scope separately, keeps guidance distinct from reported results, and brings a reviewer back to the issuer's document.

The sample contains 36 manually labeled statement paraphrases from three historical issuer disclosures. Source, reporting period and numeric search text are curated metadata. The demo rules infer metric, product or company scope, statement status and reporting basis. A separate run invokes the original corpus skill to find term occurrences and produce concordance evidence. It works on the sample paraphrases. The dashboard labels them as paraphrases and links to the issuer originals for citation.

| Field | Disclosure rules | Keyword baseline |
| --- | ---: | ---: |
| Metric | 33 / 36 | 21 / 36 |
| Scope | 36 / 36 | 34 / 36 |
| Actual, guidance or authorization | 36 / 36 | 29 / 36 |
| Reporting basis | 35 / 36 | 31 / 36 |

This is a curated development sample from two companies. Its scores describe classification of the supplied statements. Benchmarking automatic extraction from raw filings would require separately labeled source spans and unseen issuers. The three metric misses in this run are the customer-count statement with a spend threshold, subscription gross margin and free cash flow margin. Review those examples in the [evaluation rows](docs/evaluation.csv).

## Use the research skill

Install the [skill directory](corpus-linguistics/) in your Codex skills directory and invoke `$corpus-linguistics`. You can also run [the Python CLI](corpus-linguistics/references/run.md) with a public URL or JSON study configuration.

The underlying workflow supports public web sampling, cleaning, word sequences, TextRank, collocation, BERTopic, sentiment, TTR, MATTR, HHI, COMET and design-dependent tests. Optional analysis dependencies are listed in the skill. Public article collection, BERTopic with TF-IDF/SVD embeddings, English and Chinese sentiment, and corpus statistics were exercised locally. The German sentiment and COMET integrations were checked with stand-ins. Running their actual model weights remains unverified.

## Code and data

The MIT license covers the repository's original code and documentation. The public example contains original paraphrases, normalized labels, minimal numeric locators and links to the issuers. Issuer filings retain their respective rights. The repository excludes local coursework, crawled full text and model caches. Source provenance is recorded in [sources.json](examples/sources.json).
