"""Score every model's predictions against the goals and against StatsBomb's own xG.

    python -m src.evaluate          valid, raw predictions only: for comparing models
    python -m src.evaluate --test   the final report on test, every model at once

The calibrators are fit on valid, so only raw predictions are scored there. Test is the
held-out score: run --test once, after every modelling choice has been made.

Reads predictions/*.parquet (written by save_predictions) and data/shots.parquet, and writes
results/<split>_report.md (every table below), the same tables as CSV, and calibration plots.
Penalties are left out, as in load_dataset. Every difference comes with a 95% interval from a
paired bootstrap over matches (shots in one match are not independent).
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.dataset import PREDICTIONS, ROOT, SHOTS  # noqa: E402

RESULTS = ROOT / "results"
N_BOOT = 2000
MIN_MATCHES = 10  # fewer matches than this and a bootstrap over matches means nothing
EPS = 1e-6
STATSBOMB = "statsbomb"
# the model the paper leads with, chosen before test was scored: gradient boosting on every
# feature except the two hand-tagged flags, Platt-calibrated (two parameters fit on other
# competitions transfer more safely than isotonic's step function)
HEADLINE, HEADLINE_METHOD = "gbm_base_ff_no_tags", "platt"
MODEL_ORDER = ["lr", "gbm"]
FEATURE_SET_ORDER = [
    "geometry",
    "base",
    "base_ff",
    "base_ff_no_tags",
    "base_ff_temporal",
    "geometry_360",
    "base_360",
    "base_ff_360",
]
METHODS = ["raw", "platt", "isotonic"]
SLICES = ["competition_gender", "competition_name", "data_version", "has_360"]


# --- metrics -----------------------------------------------------------------------------


def logit(p):
    return np.log(p / (1 - p))


def shot_log_loss(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def shot_brier(y, p):
    return (p - y) ** 2


def calibration_slope(y, p):
    """slope b of goal ~ a + b * logit(p): 1 is ideal, below 1 the predictions are too
    extreme (overconfident), above 1 too timid"""
    fit = LogisticRegression(penalty=None, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return fit.coef_[0, 0]


def ece(y, p, bins=10):
    """expected calibration error: mean |predicted - observed| over 10 equal-size bins"""
    b = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"b": b, "y": y, "p": p}).groupby("b").agg(
        n=("y", "size"), y=("y", "mean"), p=("p", "mean")
    )
    return (g["n"] * (g["p"] - g["y"]).abs()).sum() / g["n"].sum()


def scores(y, p):
    return {
        "shots": len(y),
        "goals": int(y.sum()),
        "goal_rate": y.mean(),
        "mean_xg": p.mean(),
        "log_loss": shot_log_loss(y, p).mean(),
        "brier": shot_brier(y, p).mean(),
        "auc": roc_auc_score(y, p),
        "cal_slope": calibration_slope(y, p),
        "ece": ece(y, p),
    }


class MatchBootstrap:
    """95% intervals for the mean of a per-shot quantity, resampling whole matches"""

    def __init__(self, match_ids, n=N_BOOT, seed=0):
        self.codes, matches = pd.factorize(match_ids)
        self.m = len(matches)
        self.idx = np.random.default_rng(seed).integers(0, self.m, (n, self.m))
        self.counts = np.bincount(self.codes, minlength=self.m)

    def mean_ci(self, values):
        sums = np.bincount(self.codes, weights=values, minlength=self.m)
        boot = sums[self.idx].sum(1) / self.counts[self.idx].sum(1)
        return values.mean(), *np.percentile(boot, [2.5, 97.5])


def ci(mean, lo, hi):
    return f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]"


# --- loading -------------------------------------------------------------------------------


def parse(name):
    """'gbm_base_ff_360_platt' -> ('gbm', 'base_ff_360', 'platt')"""
    model, rest = name.split("_", 1)
    feature_set, method = rest.rsplit("_", 1)
    return model, feature_set, method


def sort_key(name):
    if name == STATSBOMB:
        return (-1, 0, 0)
    model, feature_set, method = parse(name)

    def position(items, item):
        return items.index(item) if item in items else len(items)

    return (
        position(MODEL_ORDER, model),
        position(FEATURE_SET_ORDER, feature_set),
        position(METHODS, method),
    )


def label(name):
    if name == STATSBOMB:
        return "StatsBomb xG"
    model, feature_set, method = parse(name)
    return f"{model.upper()} {feature_set} ({method})"


def load(split, calibrated):
    """shots of the split (no penalties) and a table of predictions, one column per model"""
    shots = pd.read_parquet(
        SHOTS, columns=["shot_id", "match_id", "split", "is_penalty", "is_goal"] + SLICES
    )
    shots = shots[(shots["split"] == split) & (shots["is_penalty"] == 0)]
    shots = shots.set_index("shot_id")
    files = {STATSBOMB: PREDICTIONS / "statsbomb_xg.parquet"}
    for f in PREDICTIONS.glob(f"*_{split}.parquet"):
        name = f.stem[: -len(split) - 1]
        if calibrated or name.endswith("_raw"):
            files[name] = f
    preds = pd.DataFrame(
        {
            name: pd.read_parquet(f).set_index("shot_id")["p_goal"].reindex(shots.index)
            for name, f in files.items()
        }
    )
    missing = preds.columns[preds.isna().any()].tolist()
    if missing:
        raise ValueError(f"predictions missing for some {split} shots: {missing}")
    preds = preds[sorted(preds.columns, key=sort_key)].clip(EPS, 1 - EPS)
    return shots, preds


# --- tables --------------------------------------------------------------------------------


def model_table(shots, preds):
    """every model on every shot, and its difference from StatsBomb's xG"""
    y = shots["is_goal"].to_numpy(float)
    boot = MatchBootstrap(shots["match_id"].to_numpy())
    sb = preds[STATSBOMB].to_numpy()
    rows = []
    for name in preds:
        p = preds[name].to_numpy()
        row = {"model": name, **scores(y, p)}
        if name != STATSBOMB:
            row["d_log_loss_vs_statsbomb"] = ci(
                *boot.mean_ci(shot_log_loss(y, p) - shot_log_loss(y, sb))
            )
            row["d_brier_vs_statsbomb"] = ci(
                *boot.mean_ci(shot_brier(y, p) - shot_brier(y, sb))
            )
        rows.append(row)
    return pd.DataFrame(rows)


def compare(shots, preds, pairs):
    """B against A for each (A, B) pair present; a negative difference means B is better"""
    y = shots["is_goal"].to_numpy(float)
    boot = MatchBootstrap(shots["match_id"].to_numpy())
    rows = []
    for a, b in pairs:
        if a not in preds or b not in preds:
            continue
        pa, pb = preds[a].to_numpy(), preds[b].to_numpy()
        sa, sb = scores(y, pa), scores(y, pb)
        rows.append(
            {
                "A": a,
                "B": b,
                "log_loss_A": sa["log_loss"],
                "log_loss_B": sb["log_loss"],
                "d_log_loss": ci(*boot.mean_ci(shot_log_loss(y, pb) - shot_log_loss(y, pa))),
                "d_brier": ci(*boot.mean_ci(shot_brier(y, pb) - shot_brier(y, pa))),
                "auc_A": sa["auc"],
                "auc_B": sb["auc"],
                "cal_slope_A": sa["cal_slope"],
                "cal_slope_B": sb["cal_slope"],
                "ece_A": sa["ece"],
                "ece_B": sb["ece"],
            }
        )
    return pd.DataFrame(rows)


def slice_table(shots, preds, name):
    """one model against StatsBomb's xG within each competition, gender, data version"""
    y_all = shots["is_goal"].to_numpy(float)
    p_all, sb_all = preds[name].to_numpy(), preds[STATSBOMB].to_numpy()
    match_ids = shots["match_id"].to_numpy()
    rows = []
    for column in SLICES:
        for value, idx in shots.groupby(column, dropna=False).indices.items():
            y, p, sb = y_all[idx], p_all[idx], sb_all[idx]
            matches = len(np.unique(match_ids[idx]))
            diff = shot_log_loss(y, p) - shot_log_loss(y, sb)
            rows.append(
                {
                    "slice": column,
                    "value": value,
                    "matches": matches,
                    "shots": len(idx),
                    "goals": int(y.sum()),
                    "goal_rate": y.mean(),
                    "mean_xg_model": p.mean(),
                    "mean_xg_statsbomb": sb.mean(),
                    "log_loss_model": shot_log_loss(y, p).mean(),
                    "log_loss_statsbomb": shot_log_loss(y, sb).mean(),
                    "d_log_loss": ci(*MatchBootstrap(match_ids[idx]).mean_ci(diff))
                    if matches >= MIN_MATCHES
                    else f"{diff.mean():+.4f} (too few matches for an interval)",
                }
            )
    return pd.DataFrame(rows)


def markdown(df):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.4f}"
        return str(v)

    lines = [
        "| " + " | ".join(df.columns) + " |",
        "|" + "|".join("---" for _ in df.columns) + "|",
    ]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# --- plots ---------------------------------------------------------------------------------


def calibration_plot(shots, preds, names, path, title, bins=20):
    """observed goal rate against mean predicted xG, in equal-size bins of each model's xG"""
    y = shots["is_goal"].to_numpy(float)
    names = [n for n in names if n in preds]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, top in zip(axes, [1.0, 0.3]):
        ax.plot([0, top], [0, top], color="grey", lw=1, ls="--", label="perfect calibration")
        for name in names:
            p = preds[name].to_numpy()
            b = pd.qcut(p, bins, labels=False, duplicates="drop")
            g = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").mean()
            ax.plot(g["p"], g["y"], marker="o", ms=3.5, lw=1.2, label=label(name))
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel("predicted xG (mean in bin)")
        ax.set_ylabel("observed goal rate")
        ax.set_title("all shots" if top == 1 else f"zoom: xG up to {top}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(title)
    fig.text(0.99, 0.01, "Data: StatsBomb open data", ha="right", fontsize=7, color="grey")
    fig.tight_layout()
    for suffix in [".png", ".pdf"]:
        fig.savefig(path.with_suffix(suffix), dpi=200)
    plt.close(fig)


# --- report --------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", action="store_true", help="score test: the final report")
    split = "test" if parser.parse_args().test else "valid"
    methods = METHODS if split == "test" else ["raw"]
    headline = f"{HEADLINE}_{HEADLINE_METHOD if split == 'test' else 'raw'}"

    shots, preds = load(split, calibrated=split == "test")
    on_360 = shots["has_360"].to_numpy()
    RESULTS.mkdir(exist_ok=True)

    models = model_table(shots, preds)
    ablation = compare(
        shots,
        preds,
        [(f"{m}_base_ff_{x}", f"{m}_base_ff_no_tags_{x}") for m in MODEL_ORDER for x in methods],
    )
    pairs_360 = [
        (a, b)
        for m in MODEL_ORDER
        for x in methods
        for a, b in [
            (f"{m}_base_{x}", f"{m}_base_ff_{x}"),  # reference: the event freeze frame
            (f"{m}_geometry_{x}", f"{m}_geometry_360_{x}"),
            (f"{m}_base_{x}", f"{m}_base_360_{x}"),
            (f"{m}_base_ff_{x}", f"{m}_base_ff_360_{x}"),
            (f"{m}_base_ff_{x}", f"{m}_base_ff_temporal_{x}"),
        ]
    ]
    study_360 = compare(shots[on_360], preds[on_360], pairs_360)
    sb_360 = pd.DataFrame(
        [{"model": STATSBOMB, **scores(shots["is_goal"].to_numpy(float)[on_360],
                                         preds[STATSBOMB].to_numpy()[on_360])}]
    )
    slices = slice_table(shots, preds, headline)

    for table, name in [
        (models, "models"),
        (ablation, "ablation"),
        (study_360, "360"),
        (slices, "slices"),
    ]:
        table.to_csv(RESULTS / f"{split}_{name}.csv", index=False)

    calibration_plot(
        shots,
        preds,
        [STATSBOMB, f"{HEADLINE}_raw"]
        + [f"{HEADLINE}_{x}" for x in methods if x != "raw"]
        + [f"lr_base_ff_no_tags_{HEADLINE_METHOD if split == 'test' else 'raw'}"],
        RESULTS / f"calibration_{split}",
        f"Calibration on {split} ({len(shots):,} shots, held-out competitions)",
    )
    calibration_plot(
        shots[on_360],
        preds[on_360],
        [STATSBOMB]
        + [f"gbm_{s}_raw" for s in ["base", "base_360", "base_ff", "base_ff_360", "base_ff_temporal"]],
        RESULTS / f"calibration_{split}_360",
        f"Calibration on the {on_360.sum():,} {split} shots with 360 data (raw models)",
        bins=10,
    )

    main_columns = ["model", "log_loss", "brier", "auc", "cal_slope", "ece", "mean_xg",
                    "d_log_loss_vs_statsbomb", "d_brier_vs_statsbomb"]
    y = shots["is_goal"]
    report = [
        f"# Results on {split}",
        "",
        f"{len(shots):,} non-penalty shots, {int(y.sum()):,} goals ({y.mean():.1%}), "
        f"{shots['match_id'].nunique():,} matches. Differences are B minus A (or model minus "
        "StatsBomb) with a 95% interval from a paired bootstrap over matches; negative log-loss "
        "and Brier differences are improvements. cal_slope: 1 is ideal, above 1 the model is "
        "too timid, below 1 too extreme. ece: mean gap between predicted and observed rate "
        "over 10 equal-size bins.",
        "" if split == "test" else "\nValid: raw predictions only, since the calibrators were "
        "fit on valid.\n",
        "## Every model against StatsBomb's xG",
        "",
        markdown(models[main_columns]),
        "",
        "## Ablation: without the hand-tagged one_on_one and open_goal",
        "",
        markdown(ablation),
        "",
        f"## 360 study, on the {on_360.sum():,} shots with 360 data",
        "",
        "base -> base_ff is the event freeze frame, for reference. _360 adds the freeze-frame "
        "features measured on the shot's own 360 frame; base_ff_temporal adds features from "
        "the 360 frames before the shot (src/study360/temporal.py).",
        "",
        markdown(study_360),
        "",
        "StatsBomb's xG on the same shots:",
        "",
        markdown(sb_360[["model", "log_loss", "brier", "auc", "cal_slope", "ece"]]),
        "",
        f"## {label(headline)} against StatsBomb's xG, by slice",
        "",
        markdown(slices),
        "",
    ]
    text = "\n".join(report)
    (RESULTS / f"{split}_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
