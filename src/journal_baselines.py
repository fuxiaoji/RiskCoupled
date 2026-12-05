"""Combine baseline scores already evaluated on the frozen wide panels."""
import math
from statistics import mean

from journal_evidence import A, R, get, read, write


BASE = R / "baselines"
GROUPS = {
    "Classical": (
        ("historical_frequency", "Historical frequency"),
        ("historical_simulation", "Historical simulation"),
        ("ewma_gaussian", "EWMA Gaussian"),
        ("copula", "Dynamic factor Student-t copula"),
    ),
    "Neural": (
        ("independent_mlp", "Independent MLP"),
        ("market_independent_mlp", "Market-conditioned MLP"),
        ("history", "History-only structured"),
        ("direct", "Direct identity"),
        ("direct_long", "Extended Direct (primary severity)"),
        ("direct_long_native", "Extended Direct (alternate severity)"),
    ),
    "Autoregressive": (
        ("standard_ar", "Standard AR"),
        ("extended_ar", "Extended AR"),
        ("sequential", "Sequential quota AR"),
    ),
    "Diffusion": (
        ("ordinary3", "Product identity D3PM (3 steps)"),
        ("archive6", "Original discrete diffusion (12 steps)"),
        ("mdlm", "MDLM (standard mask process)"),
        ("matched6", "Earlier diffusion identity"),
        ("quota3", "Quota 3 steps (before refinement)"),
        ("quota6", "Quota 6 steps"),
    ),
    "Proposed": (
        ("quota_refit3", "RiskCoupled (primary severity)"),
        ("rc_alternate", "RiskCoupled (alternate severity)"),
    ),
}
DISCRETE = ("joint_nll", "conditional_count_rps", "asset_brier_ex_ante", "pair_brier_ex_ante")
PORTFOLIO = ("CRPS", "FZ0", "VaR", "ES", "breach")
JOINT = ("joint_event_probability", "joint_event_observed", "joint_event_brier")
PORTFOLIO_LEVELS = (0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99)


def local(filename):
    path = BASE / filename
    return read(path) if path.exists() else []


def average(rows, value, **criteria):
    selected = []
    for row in rows:
        for field, desired in criteria.items():
            actual = row.get(field)
            if isinstance(desired, float):
                if actual in (None, "") or float(actual) != desired:
                    break
            elif str(desired) != actual:
                break
        else:
            sample = row.get(value)
            if sample not in (None, "") and math.isfinite(float(sample)):
                selected.append(float(sample))
    return mean(selected) if selected else None


def metrics_by_model():
    discrete = A("wide_scores")
    archived_f = A("wide_finance")
    archived_j = A("wide_joint_events")
    direct_discrete = A("credit_scores")
    direct_f = A("credit_finance")
    direct_j = A("credit_joint_events")
    ar_scores = local("ar_scores.csv")
    added_scores = local("classical_summary.csv") + local("mdlm_summary.csv")
    merged = []
    finance = []
    for width in (64, 128):
        key = {"width": width}
        primary = get(discrete, "value", **key, model="quota_refit3", metric="joint_nll")
        alternate = get(discrete, "value", **key, model="quota_refit3", metric="native6_marks_joint_nll")
        for group, models in GROUPS.items():
            for model, name in models:
                alias = {"direct_long_native": "direct_long", "rc_alternate": "quota_refit3"}.get(model, model)
                row_key = dict(key, model=model)
                if group != "Proposed" and model != alias:
                    values = {m: None for m in DISCRETE}
                    values["joint_nll"] = get(discrete, "value", **key, model=alias, metric="native6_marks_joint_nll")
                else:
                    values = {}
                    for metric in DISCRETE:
                        effective = "native6_marks_joint_nll" if model=="rc_alternate" and metric=="joint_nll" else metric
                        value = average(added_scores, "value", **row_key, metric=metric)
                        if value is None:
                            value = average(ar_scores, "value", **row_key, metric=metric)
                        if value is None:
                            value = get(discrete, "value", **key, model=alias, metric=effective)
                        if value is None and model == "direct_long":
                            value = get(direct_discrete, "value", **key, model=alias, metric=effective)
                        values[metric] = value
                baseline_key = {"width": width, "model": model}
                archive_model = {"rc_alternate": "quota_native6", "extended_ar": "arplus"}.get(model, model)
                portfolio_rows = direct_f if model == "direct_long" else archived_f
                events = direct_j if model == "direct_long" else archived_j
                for portfolio in (0, 1, 2):
                    for level in PORTFOLIO_LEVELS:
                        for metric in PORTFOLIO:
                            value = average(added_scores, "value", **baseline_key, metric=metric, portfolio=portfolio, level=level)
                            if value is None and model == "standard_ar":
                                value = average(local_ar_finance, metric, **baseline_key, portfolio=portfolio, level=level)
                            if value is None:
                                value = average(portfolio_rows, metric, **key, model=archive_model, portfolio=portfolio, level=level)
                            if value is not None:
                                finance.append(dict(**baseline_key, domain="portfolio", portfolio=portfolio, level=level, metric=metric, value=value))
                            if portfolio == 0 and level == .95:
                                values[metric] = value
                    for metric in JOINT:
                        value = average(added_scores, "value", **baseline_key, metric=metric, portfolio=portfolio, level=.95)
                        field = metric.removeprefix("joint_event_")
                        if value is None and model == "standard_ar":
                            value = average(local_ar_joint, field, **baseline_key, pair=portfolio)
                        if value is None:
                            if field == "probability" and model == "direct_long":
                                field = "predicted"
                            value = average(events, field, **key, model=archive_model, pair=portfolio)
                        if value is not None:
                            finance.append(dict(**baseline_key, domain="joint", portfolio=portfolio, level=.95, metric=metric, value=value))
                nll = values["joint_nll"]
                log_ratio = width * (nll - alternate) if nll is not None else None
                primary_log_ratio = width * (nll - primary) if nll is not None else None
                merged.append(dict(**row_key, family=group, name=name, **values,
                                   probability_ratio_rc_primary_over_model=math.exp(primary_log_ratio) if primary_log_ratio is not None else None,
                                   log_probability_ratio_rc_alt_over_model=log_ratio,
                                   probability_ratio_rc_alt_over_model=math.exp(log_ratio) if log_ratio is not None else None))
    return merged, finance


def comparisons(discrete):
    output = []
    new = local("classical_pairs.csv") + local("mdlm_pairs.csv")
    ar = local("ar_pairs.csv")
    wide = A("wide_pairs")
    wf = A("wide_finance_pairs")
    aliases = {"rc_alternate":"quota_refit3", "extended_ar":"arplus", "direct_long_native":"direct_long"}
    for ref in discrete:
        model, width = ref["model"], ref["width"]
        for metric in DISCRETE + ("CRPS",):
            if ref[metric] is None or model in ("quota_refit3", "rc_alternate"):
                continue
            candidates = ("quota_refit3", "rc_alternate") if metric == "joint_nll" else ("quota_refit3",)
            for candidate in candidates:
                if not same_likelihood_variant(model, candidate, metric):
                    continue
                chosen = find_pair(ar, width, candidate, "reference", model, metric)
                if chosen is None:
                    archived_metric = "native6_marks_joint_nll" if candidate == "rc_alternate" else metric
                    chosen = find_pair(wf if metric == "CRPS" else wide, width,
                                       aliases.get(candidate, candidate), "reference",
                                       aliases.get(model, model), archived_metric)
                if chosen is None and candidate == "quota_refit3":
                    chosen = find_pair(new, width, model, None, None, metric)
                if chosen is None:
                    continue
                delta, low, high = (float(chosen[k]) for k in ("delta", "lower", "upper"))
                if not all(math.isfinite(x) for x in (delta, low, high)):
                    continue
                output.append(dict(width=width, model=model, candidate=candidate, metric=metric,
                                   delta_rc_minus_comparator=delta, low95=low, high95=high,
                                   dates=chosen.get("dates", ""),
                                   ratio_lower=math.exp(-width*high) if metric=="joint_nll" else None,
                                   ratio_upper=math.exp(-width*low) if metric=="joint_nll" else None))
    return output


def same_likelihood_variant(model, candidate, metric):
    if metric != "joint_nll":
        return True
    if candidate == "rc_alternate":
        return model in ("archive6", "direct_long_native", "standard_ar", "extended_ar")
    return model != "direct_long_native"


def find_pair(rows, width, candidate, other_field, comparator, metric):
    return next((x for x in rows if x["width"] == str(width) and x["model"] == candidate
                and (other_field is None or x[other_field] == comparator)
                and x["metric"] == metric
                and (metric != "CRPS" or
                     (x["portfolio"] == "0" and float(x["level"]) == .95))), None)


def build():
    merged, finance = metrics_by_model()
    paired = comparisons(merged)
    write(R / "baseline_main_scores.csv", merged)
    write(R / "baseline_financial_scores.csv", finance)
    write(R / "baseline_trading_day_pairs.csv", paired)
    return merged, finance


local_ar_finance = local("ar_portfolio.csv")
local_ar_joint = local("ar_joint_exceedances.csv")

if __name__ == "__main__":
    build()
