# A-share broker annual reports and investor questions

To reproduce the analysis steps with your own SSE e-Interaction data, prepare JSONL with one question per row and fields `text`, `date`, `language` and `group`. Use ISO dates and set `language` to `zh`. Cases are CITIC Securities (600030), Huatai Securities (601688), and CSC Financial (601066). Use group labels such as `600030:before`, `600030:after`, `600030:day`, and `600030:training`. The windows are March 1–30 and April 1–30, 2023, with March 31 handled separately. Normalize the text with Unicode NFKC, remove leading colons and surrounding whitespace, exclude questions shorter than twelve non-whitespace characters, and deduplicate within each issuer by date and normalized text.

With `jieba`, `scikit-learn`, `bertopic`, `plotly` and `sentence-transformers` installed, use the study JSON and run:

```sh
python corpus-linguistics/scripts/run.py examples/broker-annual-reports/study.json --out finance-run
```

Place your question file under `raw/broker-corpus.jsonl` within this example directory. The annual reports supply the event date and evidence for interpreting questions. BERTopic fits the combined question corpus. Window shares describe the selected samples.
