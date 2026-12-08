"""Design-selected tests on one row per declared analysis unit."""
import math
from collections import defaultdict
from statistics import mean, stdev


def compare(rows, spec):
    from scipy import stats

    metric, test = spec["metric"], spec["test"]
    grouped = defaultdict(list)
    missing = defaultdict(int)
    for row in rows:
        key = str(row["group"])
        try:
            value = float(row[metric])
        except (KeyError, ValueError, TypeError):
            missing[key] += 1
            continue
        if not math.isfinite(value):
            missing[key] += 1
            continue
        grouped[key].append((str(row.get("pair_id") or ""), value))
    names = spec.get("groups") or sorted(set(grouped) | set(missing))
    if len(names) != len(set(names)):
        raise ValueError("Statistics groups must be distinct")
    data = [[value for _, value in grouped[name]] for name in names]
    tables = {"statistics_groups": [
        {"group": name, "metric": metric, "n": len(values), "missing": missing[name],
         "mean": mean(values) if values else None, "sd": stdev(values) if len(values) > 1 else None}
        for name, values in zip(names, data)
    ]}

    def note(reason):
        return {**tables, "statistics_note": [{"test": test, "metric": metric, "reason": reason}]}

    if test in {"anova", "welch_anova"}:
        if len(names) < 3 or any(len(values) < 2 for values in data):
            return note("Need at least three independent groups with two usable units each")
        if test == "welch_anova" and any(stdev(values) == 0 for values in data):
            return note("Welch ANOVA requires positive group variances")
        if test == "anova":
            outcome = stats.f_oneway(*data)
        else:
            outcome = stats.f_oneway(*data, equal_var=False)
        overall = mean(value for values in data for value in values)
        ss_between = sum(len(values) * (mean(values) - overall) ** 2 for values in data)
        ss_total = sum((value - overall) ** 2 for values in data for value in values)
        effect = {"eta_squared_descriptive": ss_between / ss_total if ss_total else None}
    else:
        if len(names) != 2 or any(len(values) < 2 for values in data):
            return note("Need exactly two groups with at least two usable units each")
        first, second = data
        if test in {"paired_t", "wilcoxon"}:
            pairs = []
            for name in names:
                mapped = dict(grouped[name])
                if "" in mapped or len(mapped) != len(grouped[name]):
                    return note("A non-empty, unique pair_id per group is required")
                pairs.append(mapped)
            keys = sorted(pairs[0].keys() & pairs[1].keys())
            tables["statistics_pairs"] = [{"pair_id": key, "group_a": names[0], "group_b": names[1],
                                           "value_a": pairs[0][key], "value_b": pairs[1][key],
                                           "difference_a_minus_b": pairs[0][key] - pairs[1][key]} for key in keys]
            if len(keys) < 2:
                return note("Fewer than two complete pairs")
            first, second = ([mapping[key] for key in keys] for mapping in pairs)
            deltas = [a - b for a, b in zip(first, second)]
            effect = {"n_pairs": len(keys), "unmatched_a": len(pairs[0]) - len(keys),
                      "unmatched_b": len(pairs[1]) - len(keys), "mean_difference": mean(deltas)}
            if test == "paired_t":
                if stdev(deltas) == 0:
                    return note("Constant paired differences give no usable sampling variance")
                outcome = stats.ttest_rel(first, second)
                interval = outcome.confidence_interval()
                effect.update(ci_low=interval.low, ci_high=interval.high,
                              cohens_dz=mean(deltas) / stdev(deltas))
            else:
                nonzero = [value for value in deltas if value]
                if not nonzero:
                    return note("All paired differences equal zero")
                outcome = stats.wilcoxon(deltas, alternative="two-sided", zero_method="wilcox")
                ranks = stats.rankdata([abs(value) for value in nonzero])
                effect["rank_biserial"] = sum(math.copysign(rank, value)
                                               for rank, value in zip(ranks, nonzero)) / sum(ranks)
        elif test == "welch":
            if stdev(first) == stdev(second) == 0:
                return note("Both groups have zero sampling variance")
            outcome = stats.ttest_ind(first, second, equal_var=False)
            interval = outcome.confidence_interval()
            difference = mean(first) - mean(second)
            pooled_sd = math.sqrt(((len(first) - 1) * stdev(first) ** 2 +
                                   (len(second) - 1) * stdev(second) ** 2) /
                                  (len(first) + len(second) - 2))
            correction = 1 - 3 / (4 * (len(first) + len(second)) - 9)
            effect = {"mean_difference": difference, "ci_low": interval.low, "ci_high": interval.high,
                      "hedges_g_pooled": correction * difference / pooled_sd}
        elif test == "proportions_z":
            if any(value not in {0, 1} for value in first + second):
                return note("Two-proportion z requires one independent 0/1 value per unit")
            pooled = (sum(first) + sum(second)) / (len(first) + len(second))
            if min(p * n for p in (pooled, 1 - pooled) for n in (len(first), len(second))) < 5:
                return note("Sparse expected counts; use Fisher exact for independent groups")
            difference = mean(first) - mean(second)
            stat = difference / math.sqrt(pooled * (1 - pooled) * (1 / len(first) + 1 / len(second)))
            pvalue = 2 * stats.norm.sf(abs(stat))
            se = math.sqrt(sum(mean(values) * (1 - mean(values)) / len(values) for values in data))
            effect = {"proportion_difference": difference, "ci_low": difference - stats.norm.ppf(.975) * se,
                      "ci_high": difference + stats.norm.ppf(.975) * se}
        else:
            raise ValueError(f"Unknown statistical test: {test}")
    if test != "proportions_z":
        stat, pvalue = outcome.statistic, outcome.pvalue
        if hasattr(outcome, "df"):
            effect["df"] = outcome.df
        elif test == "anova":
            effect.update(df_between=len(names) - 1, df_within=sum(map(len, data)) - len(names))
    if not (math.isfinite(stat) and math.isfinite(pvalue)):
        return note("Undefined test statistic; inspect design, sample sizes and group variance")
    tables["statistics_test"] = [{"test": test, "metric": metric, "groups_in_order": " | ".join(names),
                                  "statistic": stat, "pvalue": pvalue, **effect}]
    return tables
