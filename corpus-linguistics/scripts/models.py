"""Optional model-backed modules. Imports stay local to the selected analysis."""
from collections import Counter, defaultdict
from statistics import mean
from pathlib import Path

from lexical import excerpt

SOCIAL_LANGUAGES = {"ar", "en", "fr", "de", "hi", "it", "es", "pt"}


def checkpoint(name, base=None):
    candidate = (base or Path.cwd()) / name
    return str(candidate.resolve()) if candidate.exists() else name


def score_examples(metric, docs, rows, value_key, label_key=None):
    by_group = defaultdict(list)
    for doc, row in zip(docs, rows):
        by_group[(doc["group"], row.get(label_key) if label_key else "")].append((row, doc))
    evidence = []
    for (_, label), entries in by_group.items():
        ordered = sorted(entries, key=lambda pair: pair[0][value_key])
        choices = [("median", ordered[len(ordered) // 2])] if label_key else [
            ("low", ordered[0]), ("high", ordered[-1])]
        for name, (row, doc) in choices:
            extra = {"value": row[value_key]}
            if metric == "comet":
                extra.update(pair_id=doc["pair_id"], source_excerpt=doc["src"][:200],
                             reference_excerpt=doc["ref"][:200])
            if label:
                extra["label"] = label
            evidence.append(excerpt(metric, name, doc, (0, min(200, len(doc["text"]))), **extra))
    return evidence


def sentiment(docs, config, base):
    rows = []
    classifier = None
    german_model = None
    for doc in docs:
        language = doc["language"]
        backend = config.get("sentiment_backend", "auto")
        if backend == "auto":
            backend = {"en": "textblob", "zh": "snownlp", "de": "germansentiment"}.get(language, "transformers")
            if config.get("sentiment_model") or (
                config.get("genre") == "social_media" and language in SOCIAL_LANGUAGES
            ):
                backend = "transformers"
        text = doc["text"]
        if backend == "textblob" and language == "en":
            from textblob import TextBlob
            score = float(TextBlob(text).sentiment.polarity)
            label = "positive" if score > 0.05 else "negative" if score < -0.05 else "neutral"
            model_name = "TextBlob PatternAnalyzer"
        elif backend == "snownlp" and language == "zh":
            from snownlp import SnowNLP
            score = float(SnowNLP(text).sentiments)
            label = "positive" if score > 0.60 else "negative" if score < 0.40 else "neutral"
            model_name = "SnowNLP default"
        elif backend == "germansentiment" and language == "de":
            from germansentiment import SentimentModel
            if german_model is None:
                german_model = SentimentModel()
            classes, probabilities = german_model.predict_sentiment([text], output_probabilities=True)
            scores = dict(probabilities[0])
            score = float(scores["positive"] - scores["negative"])
            label = classes[0]
            model_name = "oliverguhr/german-sentiment-bert"
        elif backend == "transformers":
            from transformers import pipeline
            model_name = config.get("sentiment_model")
            labels = config.get("sentiment_label_map", {})
            if not model_name and config.get("genre") == "social_media" and language in SOCIAL_LANGUAGES:
                model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
                labels = {"positive": "positive", "neutral": "neutral", "negative": "negative"}
            labels = {key.casefold(): value for key, value in labels.items()}
            if not model_name or not labels or set(labels.values()) - {"positive", "negative", "neutral"}:
                raise ValueError("Set sentiment_model and sentiment_label_map for this language/domain")
            if classifier is None:
                classifier = pipeline("sentiment-analysis", model=checkpoint(model_name, base))
            prediction = classifier(text, truncation=True, top_k=None)
            if any(item["label"].casefold() not in labels for item in prediction):
                raise ValueError("sentiment_label_map must cover every model label")
            best = max(prediction, key=lambda item: item["score"])
            label = labels[best["label"].casefold()]
            score = sum(float(item["score"]) * {"positive": 1, "negative": -1, "neutral": 0}[
                labels[item["label"].casefold()]] for item in prediction)
        else:
            raise ValueError(f"Incompatible sentiment backend/language: {backend}/{language}")
        rows.append({"doc_id": doc["doc_id"], "group": doc["group"], "label": label,
                     "sentiment_score": score, "model": model_name, "language": language,
                     "input_policy": "model_truncation" if backend in {"transformers", "germansentiment"}
                     else "whole_unit"})
    counts = Counter((row["group"], row["model"], row["language"], row["label"]) for row in rows)
    totals = Counter((row["group"], row["model"], row["language"]) for row in rows)
    shares = [{"group": group, "model": model, "language": lang, "label": label,
               "count": count, "n": totals[group, model, lang], "share": count / totals[group, model, lang]}
              for (group, model, lang, label), count in sorted(counts.items())]
    return {"sentiment": rows, "sentiment_summary": shares,
            "sentiment_evidence": score_examples("sentiment", docs, rows, "sentiment_score", "label")}


def topics(docs, tokenizer, config, out, base=None):
    from bertopic import BERTopic
    import numpy as np
    import plotly.express as px
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from umap import UMAP

    size = int(config.get("min_topic_size", 5))
    if size < 2 or len(docs) < max(8, size * 2):
        raise ValueError("Need at least 8 units and twice the configured minimum topic size")
    embedding_name = config.get("topic_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    seed = int(config.get("seed", 42))
    cleaned = [d["text"] for d in docs]
    terms = [tokenizer.terms(d["text"], d["language"]) for d in docs]
    prepared = [" ".join(words) for words in terms]
    if not any(terms):
        raise ValueError("No topic terms after filtering")
    if config.get("topic_embedding_backend") == "tfidf_svd":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None,
                                     lowercase=False, ngram_range=(1, 2), min_df=2)
        matrix = vectorizer.fit_transform(prepared)
        n_components = min(80, min(matrix.shape) - 1)
        if n_components < 2:
            raise ValueError("Insufficient dimensions for TF-IDF/SVD topic embeddings")
        embeddings = normalize(TruncatedSVD(n_components=n_components, random_state=seed).fit_transform(matrix))
        embedding_name = "TF-IDF + TruncatedSVD"
        input_policy = f"dimensions={n_components}"
    elif config.get("topic_embeddings"):
        embeddings = np.load((base or Path.cwd()) / config["topic_embeddings"], allow_pickle=False)
        input_policy = "supplied_embeddings_in_corpus_order"
    else:
        embedding_model = SentenceTransformer(checkpoint(embedding_name, base))
        embeddings = embedding_model.encode(cleaned, show_progress_bar=False)
        input_policy = f"encoder_max_seq_length={embedding_model.max_seq_length}"
    # BERTopic's English preprocessing discards non-Latin tokens.
    topic_language = "english" if all(d["language"] == "en" for d in docs) else "multilingual"
    model = BERTopic(language=topic_language, min_topic_size=size,
                     umap_model=UMAP(n_neighbors=min(15, len(docs) - 1),
                                     n_components=min(5, len(docs) - 2), metric="cosine",
                                     random_state=seed),
                     vectorizer_model=CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False),
                     calculate_probabilities=False, verbose=False)
    assigned, _ = model.fit_transform(prepared, embeddings)
    labels = {int(row.Topic): row.Name for row in model.get_topic_info().itertuples()}
    groups = Counter(d["group"] for d in docs)
    counts = Counter((doc["group"], int(topic)) for doc, topic in zip(docs, assigned))
    rows = [{"doc_id": d["doc_id"], "url": d["url"], "group": d["group"], "topic": int(topic),
             "topic_label": labels[int(topic)]} for d, topic in zip(docs, assigned)]
    shares = [{"group": group, "topic": topic, "topic_label": labels[topic],
               "count": counts[group, topic], "n": total, "share": counts[group, topic] / total}
              for group, total in sorted(groups.items()) for topic in sorted(labels)]
    px.bar(shares, x="topic_label", y="share", color="group", barmode="group",
           labels={"share": "Share of units within group", "topic_label": "Topic"}).write_html(
               out / "topics_group_share.html", include_plotlyjs=True)
    evidence, similarities, term_scores = [], [], []
    valid = [topic for topic in sorted(labels) if topic != -1]
    notes = [{"item": "embeddings", "detail": f"{embedding_name} | {input_policy}"},
             {"item": "settings", "detail": f"seed={seed}; min_topic_size={size}; count={len(docs)}"}]
    for topic in valid:
        selected = model.get_topic(topic)
        term_scores.extend({"topic": topic, "word": word, "weight": weight} for word, weight in selected if word)
        keys = {word for word, _ in selected[:8]}
        examples = [(-len(keys.intersection(wordlist)), doc["doc_id"], doc)
                    for doc, wordlist, assignment in zip(docs, terms, assigned) if assignment == topic]
        by_group = defaultdict(int)
        for _, _, doc in sorted(examples):
            if by_group[doc["group"]] < 2:
                match = next(((start, end) for word, start, end in tokenizer.spans(doc["text"], doc["language"])
                              if word in keys), (0, 0))
                begin = max(0, match[0] - 70)
                evidence.append(excerpt("topics", labels[topic], doc, (begin, min(len(doc["text"]), begin + 200)),
                                        topic=topic))
                by_group[doc["group"]] += 1
    if valid:
        model.visualize_barchart(topics=valid[:12], n_words=8).write_html(
            out / "topics_keywords.html", include_plotlyjs=True)
    if len(valid) >= 2:
        positions = [sorted(labels).index(topic) for topic in valid]
        matrix = cosine_similarity(model.c_tf_idf_[positions])
        names = [labels[topic] for topic in valid]
        px.imshow(matrix, x=names, y=names, zmin=0, zmax=1, color_continuous_scale="Blues",
                  labels={"color": "Cosine (c-TF-IDF)"}).write_html(
                      out / "topics_similarity.html", include_plotlyjs=True)
        for i, topic in enumerate(valid):
            similarities.extend({"topic_a": topic, "topic_b": other, "cosine": float(matrix[i, j])}
                                for j, other in enumerate(valid))
        hierarchy = model.hierarchical_topics(prepared, use_ctfidf=True)
        model.visualize_hierarchy(hierarchical_topics=hierarchy, use_ctfidf=True).write_html(
            out / "topics_hierarchy.html", include_plotlyjs=True)
        hierarchy.to_csv(out / "topics_hierarchy.csv", index=False, encoding="utf-8-sig")
    else:
        notes.append({"item": "hierarchy/similarity", "detail": "Fewer than two non-outlier topics"})
    return {"topics": rows, "topics_group_summary": shares, "topics_terms": term_scores,
            "topics_similarity": similarities, "topics_evidence": evidence, "topics_notes": notes}


def comet(docs, config, base):
    from comet import download_model, load_from_checkpoint

    qe = bool(config.get("comet_qe"))
    name = config.get("comet_model")
    if qe and not name:
        raise ValueError("Specify a verified reference-free checkpoint for COMET-QE")
    name = name or "Unbabel/wmt22-comet-da"
    if any(not d["src"] or (not qe and not d["ref"]) for d in docs):
        raise ValueError("Every evaluated row must contain aligned src and required ref")
    inputs = [{"src": d["src"], "mt": d["text"], **({} if qe else {"ref": d["ref"]})} for d in docs]
    model_path = checkpoint(name, base)
    model = load_from_checkpoint(model_path if Path(model_path).is_file() else download_model(name))
    output = model.predict(inputs, batch_size=int(config.get("comet_batch_size", 8)),
                           gpus=int(config.get("comet_gpus", 0)), num_workers=0)
    rows = [{"doc_id": d["doc_id"], "group": d["group"], "pair_id": d["pair_id"],
             "comet_score": float(score), "model": name, "reference_free": qe}
            for d, score in zip(docs, output.scores, strict=True)]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row["comet_score"])
    summaries = [{"group": group, "n": len(scores), "mean": mean(scores), "model": name}
                 for group, scores in sorted(grouped.items())]
    return {"comet": rows, "comet_summary": summaries,
            "comet_evidence": score_examples("comet", docs, rows, "comet_score")}
