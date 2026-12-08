# Corpus Linguistics Toolkit

A Codex skill and Python toolkit for building comparable corpora, selecting analyses, and tracing findings to source text.

## Featured demo · 从财报到投资者提问

This case compares FY2022 annual reports and SSE e-Interaction questions for three A-share brokers: CITIC Securities, Huatai Securities, and CSC Financial. It uses their common filing date to compare two 30-day windows, applying the Skill's Chinese word-sequence, collocation, and BERTopic modules. The single page contains company filters, the event timeline, evidence from the filings, and four shared model views: topic shares, keywords, hierarchy, and cosine similarity.

[Open the demo file](docs/index.html) · [Study configuration](examples/broker-annual-reports/)

On the demo file page, select **Download raw file**, then open the downloaded HTML in a browser. The demo contains aggregates, references to public reports, and paraphrased examples. The study corpus is held separately. There are 1,161 cleaned historical records and 39 questions in the two event windows (15 before and 24 after). Window differences are descriptive.

![BERTopic topic shares, keywords, hierarchy, and cosine similarity](docs/financial-discourse-topics.png)

## Use the research skill

Install the [skill directory](corpus-linguistics/) in your Codex skills directory and invoke `$corpus-linguistics`. You can also run [the Python CLI](corpus-linguistics/references/run.md) with a public URL or JSON study configuration.

The underlying workflow supports public web sampling, cleaning, word sequences, TextRank, collocation, BERTopic, sentiment, TTR, MATTR, HHI, COMET and design-dependent tests. Optional analysis dependencies are listed in the skill. Public article collection, BERTopic with TF-IDF/SVD embeddings, English and Chinese sentiment, and corpus statistics were exercised locally. The German sentiment and COMET integrations were checked with stand-ins. Running their actual model weights remains unverified.

## Code and data

The MIT license covers the original code and documentation. The case includes aggregate results, report links, and paraphrased examples. Annual reports and historical questions retain their respective rights.
