"""Token views, phrase counts, co-occurrence and evidence spans."""
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean

WORD = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)
BOUNDARY = re.compile(r"[。！？!?；;\n]+|\.(?=\s|$)")
ABBREVIATION = re.compile(r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|St|bzw|usw|ca|z|vgl|[A-Z])|\bz\.\s*B)$")
FALLBACK_STOPS = {
    "en": "a an and as at by for from in is it of on or that the to was were with".split(),
    "de": "aber als am an auf auch aus bei das dem den der des die ein eine für im in ist mit oder und von zu".split(),
    "zh": "的 了 和 与 在 是 及 而 并 对 也".split(),
}


def excerpt(metric, item, doc, span, **extra):
    start, end = span
    return {"metric": metric, "item": item, "group": doc["group"], "doc_id": doc["doc_id"],
            "url": doc["url"], "location": doc["location"], "start": start, "end": end,
            "quote": doc["text"][start:end], **extra}


def context(text, start, end, width=70):
    return max(0, start - width), min(len(text), end + width)


class Tokenizer:
    def __init__(self, config):
        self.custom = config.get("stopwords", {})

    @lru_cache
    def stop(self, language):
        words = set(FALLBACK_STOPS.get(language, []))
        if language == "de":
            try:
                from spacy.lang.de.stop_words import STOP_WORDS
            except ImportError:
                pass
            else:
                words.update(STOP_WORDS)
        if language == "en":
            try:
                from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            except ImportError:
                pass
            else:
                words.update(ENGLISH_STOP_WORDS)
        return {word.lower() for word in words | set(self.custom.get(language, []))}

    def spans(self, text, language):
        if language == "zh":
            import jieba
            return [(word.lower(), start, end) for word, start, end in jieba.tokenize(text)
                    if any(char.isalpha() for char in word)]
        return [(match[0].lower(), match.start(), match.end()) for match in WORD.finditer(text)]

    @lru_cache(maxsize=512)
    def sentences(self, text, language):
        sentences = []
        left = 0
        for boundary in [*BOUNDARY.finditer(text), None]:
            right = boundary.start() if boundary else len(text)
            if boundary and boundary[0] == "." and ABBREVIATION.search(text[max(left, right - 12):right]):
                continue
            spans = self.spans(text[left:right], language)
            if spans:
                sentences.append([(word, left + start, left + end) for word, start, end in spans])
            if boundary:
                left = boundary.end()
        return sentences

    def terms(self, text, language):
        stop = self.stop(language)
        return [word for word, _, _ in self.spans(text, language) if word not in stop]


def moving_ttr(words, width):
    if width <= 0:
        raise ValueError("mattr_window must be positive")
    if len(words) < width:
        return None
    counts = Counter(words[:width])
    total_types = len(counts)
    for new_index in range(width, len(words)):
        old = words[new_index - width]
        counts[old] -= 1
        if not counts[old]:
            del counts[old]
        counts[words[new_index]] += 1
        total_types += len(counts)
    return total_types / (width * (len(words) - width + 1))


def lex_metrics(docs, tokens, width):
    rows, evidence = [], []
    for doc, sentences in zip(docs, tokens):
        words = [word for sentence in sentences for word, _, _ in sentence]
        counts = Counter(words)
        n = len(words)
        rows.append({"doc_id": doc["doc_id"], "group": doc["group"], "n_tokens": n,
                     "n_types": len(counts), "ttr": len(counts) / n if n else None,
                     "mattr": moving_ttr(words, width),
                     "word_hhi": sum((count / n) ** 2 for count in counts.values()) if n else None})
    summaries = []
    for group in sorted({row["group"] for row in rows}):
        for metric in ("n_tokens", "ttr", "mattr", "word_hhi"):
            available = [(row, doc) for row, doc in zip(rows, docs)
                         if row["group"] == group and row[metric] is not None]
            scores = [row[metric] for row, _ in available]
            average = mean(scores) if scores else None
            summaries.append({"group": group, "metric": metric, "n": len(scores), "mean": average})
            if available:
                ordered = sorted(available, key=lambda pair: pair[0][metric])
                for label, (row, doc) in (("low", ordered[0]), ("high", ordered[-1])):
                    evidence.append(excerpt(metric, label, doc, (0, min(200, len(doc["text"]))),
                                            value=row[metric]))
    return {"lexical": rows, "lexical_summary": summaries, "lexical_evidence": evidence}


def pagerank(graph):
    if not graph:
        return {}
    vertices = list(graph)
    n = len(vertices)
    strength = {key: sum(graph[key].values()) for key in vertices}
    scores = dict.fromkeys(vertices, 1 / n)
    for _ in range(100):
        next_scores = {
            word: 0.15 / n + 0.85 * sum(scores[other] * weight / strength[other]
                                      for other, weight in graph[word].items())
            for word in vertices
        }
        if sum(abs(next_scores[word] - scores[word]) for word in vertices) < 1e-10:
            return next_scores
        scores = next_scores
    return scores


def phrase_tables(module, docs, tokens, tokenizer, config, nodes):
    counts, left, right = Counter(), Counter(), Counter()
    spans = defaultdict(dict)
    graph = defaultdict(Counter)
    opportunities = n_tokens = 0
    window = int(config.get("window", 4))
    if window <= 0:
        raise ValueError("window must be positive")
    for doc, sentences in zip(docs, tokens):
        stop = tokenizer.stop(doc["language"])
        for sent in sentences:
            words = [word for word, _, _ in sent]
            n_tokens += len(sent)
            for i, (word, start, end) in enumerate(sent):
                if module == "ngrams":
                    for size in (2, 3):
                        phrase = tuple(words[i:i + size])
                        if len(phrase) == size and word not in stop and phrase[-1] not in stop:
                            counts[phrase] += 1
                            spans[phrase].setdefault(doc["doc_id"], (doc, start, sent[i + size - 1][2]))
                elif module == "textrank" and word not in stop:
                    spans[word].setdefault(doc["doc_id"], (doc, start, end))
                    for j in range(i + 1, min(i + window + 1, len(sent))):
                        other = words[j]
                        if other != word and other not in stop:
                            graph[word][other] += 1
                            graph[other][word] += 1
                elif module == "collocations":
                    for j in range(max(0, i - window), min(len(sent), i + window + 1)):
                        if j == i:
                            continue
                        other = words[j]
                        opportunities += 1
                        left[word] += 1
                        right[other] += 1
                        if word in nodes and other != word and other not in stop:
                            pair = (word, other)
                            counts[pair] += 1
                            spans[pair].setdefault(doc["doc_id"], (
                                doc, min(start, sent[j][1]), max(end, sent[j][2])))
    score = pagerank(graph) if module == "textrank" else counts
    minimum = int(config.get("minimum_frequency", 2))
    limit = int(config.get("top_n", 50))
    rows, evidence = [], []
    by_kind = defaultdict(list)
    group = docs[0]["group"]
    for key, value in score.items():
        if module == "textrank":
            kind = "textrank"
            info = {"item": key, "score": value}
            order = value
        elif value < minimum:
            continue
        elif module == "ngrams":
            kind = str(len(key))
            info = {"item": " ".join(key), "n": len(key), "count": value,
                    "tokens": n_tokens, "per_10000_tokens": 10000 * value / n_tokens}
            order = value
        else:
            kind = key[0]
            expected = left[key[0]] * right[key[1]] / opportunities
            order = math.log2(value / expected)
            info = {"item": " | ".join(key), "node": key[0], "collocate": key[1],
                    "count": value, "opportunities": opportunities, "expected": expected, "pmi": order}
        by_kind[kind].append((order, key, info))
    for entries in by_kind.values():
        for _, key, info in sorted(entries, key=lambda x: (-x[0], x[2]["item"]))[:limit]:
            examples = spans[key]
            info.update(group=group, document_count=len(examples))
            rows.append(info)
            for doc, start, end in list(examples.values())[:3]:
                evidence.append(excerpt(module, info["item"], doc, context(doc["text"], start, end),
                                        match_start=start, match_end=end))
    return rows, evidence, (counts, spans, n_tokens)


def analyse(module, docs, tokenizer, config):
    token_lists = [tokenizer.sentences(d["text"], d["language"]) for d in docs]
    if module == "lexical":
        return lex_metrics(docs, token_lists, int(config.get("mattr_window", 50)))
    if module == "constructions":
        return constructions(docs, token_lists, config.get("patterns", {}))
    nodes = {word.lower() for word in config.get("nodes", [])}
    if module == "collocations" and not nodes:
        coverage = Counter()
        for doc, sentences in zip(docs, token_lists):
            stop = tokenizer.stop(doc["language"])
            coverage.update(sorted({word for sent in sentences for word, _, _ in sent
                                    if word not in stop and len(word) >= 2}))
        nodes.update(word for word, _ in coverage.most_common(5))
    groups = defaultdict(list)
    for doc, tokens in zip(docs, token_lists):
        groups[doc["group"]].append((doc, tokens))
    rows, evidence, group_counts = [], [], {}
    for group, grouped in groups.items():
        grouped_docs, grouped_tokens = zip(*grouped)
        table, examples, details = phrase_tables(module, grouped_docs, grouped_tokens, tokenizer, config, nodes)
        rows.extend(table)
        evidence.extend(examples)
        group_counts[group] = details
    tables = {module: rows, module + "_evidence": evidence}
    if module == "ngrams" and len(groups) > 1:
        contrast = []
        ranked = {(row["item"], row["group"]) for row in rows}
        for item in sorted({row["item"] for row in rows}):
            phrase = tuple(item.split())
            for group, (counts, spans, n_tokens) in group_counts.items():
                count = counts[phrase]
                contrast.append({"item": item, "n": len(phrase), "group": group, "count": count,
                                 "tokens": n_tokens, "document_count": len(spans.get(phrase, {})),
                                 "per_10000_tokens": 10000 * count / n_tokens if n_tokens else None})
                if count and (item, group) not in ranked:
                    doc, start, end = next(iter(spans[phrase].values()))
                    evidence.append(excerpt(module, item, doc, context(doc["text"], start, end),
                                            match_start=start, match_end=end))
        tables["ngrams_contrast"] = contrast
    return tables


def constructions(docs, token_lists, specifications):
    if not specifications:
        raise ValueError("Set patterns to an object mapping construction names to regular expressions")
    patterns = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in specifications.items()}
    rows, evidence = [], []
    for doc, tokens in zip(docs, token_lists):
        size = sum(map(len, tokens))
        for name, pattern in patterns.items():
            hits = [match for match in pattern.finditer(doc["text"]) if match.start() < match.end()]
            rows.append({"doc_id": doc["doc_id"], "group": doc["group"], "pattern": name, "tokens": size,
                         "candidate_count": len(hits), "candidate_per_1000": 1000 * len(hits) / size if size else None})
            for match in hits:
                evidence.append(excerpt("constructions", name, doc,
                                        context(doc["text"], *match.span()), match=match[0],
                                        match_start=match.start(), match_end=match.end(), review="pending"))
    return {"constructions": rows, "constructions_evidence": evidence}
