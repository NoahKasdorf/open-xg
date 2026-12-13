"""Extended calibration evaluation; run from the open-xg repository root.

python -m src.validation.calibration_validation --test
Uses existing saved predictions; never trains or recalibrates models.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-6

def checked_arrays(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Expected nonempty, aligned 1D arrays")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid labels or probabilities")
    return y, p

def reliability_bins(y, p, n_bins=10):
    """Tie-preserving quantile bins; constant predictions form one bin."""
    y, p = checked_arrays(y, p)
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    bins = np.searchsorted(edges[1:-1], p, side="left")
    return pd.DataFrame({"bin": bins, "y": y, "p": p}).groupby("bin").agg(
        n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean")
    )

def calibration_metrics(y, p):
    y, p = checked_arrays(y, p)
    q = np.clip(p, EPS, 1-EPS)
    z = logit(q)
    g = reliability_bins(y, p)
    result = dict(log_loss=float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),
                  brier=float(np.mean((p-y)**2)),
                  ece=float(np.sum(g.n*abs(g.observed-g.predicted))/len(y)),
                  mean_xg=float(p.mean()), goal_rate=float(y.mean()),
                  bias=float(p.mean()-y.mean()),
                  auc=np.nan, intercept=np.nan, slope=np.nan,
                  calibration_in_large=np.nan)
    if np.unique(y).size == 2:
        result["auc"] = roc_auc_score(y, p)
        result["calibration_in_large"] = brentq(lambda a: expit(z+a).mean()-y.mean(), -100, 100)
        if np.ptp(z) > 0:
            fit = LogisticRegression(C=np.inf, max_iter=1000).fit(z.reshape(-1,1), y)
            result["intercept"] = float(fit.intercept_[0])
            result["slope"] = float(fit.coef_[0,0])
    return result

def match_resamples(match_ids, n_boot=500, seed=42):
    ids = np.asarray(match_ids)
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if ids.ndim != 1 or not len(ids):
        raise ValueError("Match IDs must be a nonempty 1D array")
    if pd.isna(ids).any():
        raise ValueError("Missing match IDs")
    groups = list(pd.Series(np.arange(len(ids))).groupby(ids).apply(np.asarray))
    if len(groups) < 2:
        raise ValueError("Bootstrap requires multiple matches")
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])

def paired_intervals(y, a, b, match_ids, n_boot=500, seed=42):
    """Change B minus A, with paired match-level percentile intervals."""
    y, a = checked_arrays(y, a)
    _, b = checked_arrays(y, b)
    if len(match_ids) != len(y):
        raise ValueError("Match IDs must align")
    ma, mb = calibration_metrics(y,a), calibration_metrics(y,b)
    keys = ["log_loss", "brier", "ece", "auc", "bias", "intercept", "slope", "calibration_in_large"]
    values = {k: [] for k in keys}
    for idx in match_resamples(match_ids,n_boot,seed):
        aa, bb = calibration_metrics(y[idx],a[idx]), calibration_metrics(y[idx],b[idx])
        for k in keys:
            values[k].append(bb[k]-aa[k])
    rows = []
    for k in keys:
        v = np.asarray(values[k]); v = v[np.isfinite(v)]
        lo, hi = np.percentile(v,[2.5,97.5]) if len(v) >= .95*n_boot else (np.nan,np.nan)
        rows.append(dict(metric=k, A=ma[k], B=mb[k], difference=mb[k]-ma[k],
                         ci_low=lo, ci_high=hi, valid_replicates=len(v)))
    return pd.DataFrame(rows)

def reliability_plot(y, predictions, matches, path, n_boot=500, seed=42):
    """Pointwise uncertainty in observed rates using fixed original bin edges."""
    if len(matches) != len(y):
        raise ValueError("Match IDs must align")
    if not predictions:
        raise ValueError("No predictions supplied")
    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot([0,1],[0,1],"k--",label="Perfect calibration")
    for name,p in predictions.items():
        y,p = checked_arrays(y,p)
        edges = np.unique(np.quantile(p,np.linspace(0,1,11)))
        ids = np.searchsorted(edges[1:-1],p,side="left")
        g = reliability_bins(y,p)
        draws = []
        for idx in match_resamples(matches,n_boot,seed):
            counts = np.bincount(ids[idx],minlength=int(ids.max())+1)
            goals = np.bincount(ids[idx],weights=y[idx],minlength=len(counts))
            draws.append(np.divide(goals,counts,out=np.full(len(counts),np.nan),where=counts>0)[g.index])
        lo,hi = np.nanpercentile(draws,[2.5,97.5],axis=0)
        ax.plot(g.predicted,g.observed,"o-",label=name)
        ax.vlines(g.predicted,lo,hi,alpha=.35)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted xG",ylabel="Observed goal rate",
           title="Reliability with pointwise 95% match-bootstrap intervals")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path,dpi=200); plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true",required=True,help="Evaluate frozen models on held-out test shots")
    parser.add_argument("--n-bootstrap",type=int,default=500)
    parser.add_argument("--feature-set",default="base_ff_no_tags")
    args = parser.parse_args()
    if args.n_bootstrap < 1:
        parser.error("--n-bootstrap must be positive")
    from src.evaluate import load
    shots,preds = load("test",calibrated=True)
    y = shots["is_goal"].to_numpy()
    matches = shots["match_id"].to_numpy()
    out = Path(__file__).resolve().parents[2]/"results"/"calibration_validation"
    out.mkdir(parents=True,exist_ok=True)
    names = ["statsbomb"]+[f"{m}_{args.feature_set}_{c}" for m in ("lr","gbm") for c in ("raw","platt","isotonic")]
    missing = set(names)-set(preds.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    summary = pd.DataFrame([dict(model=name,**calibration_metrics(y,preds[name])) for name in names])
    summary.to_csv(out/"calibration_metrics.csv",index=False)
    tables = []
    for m in ("lr","gbm"):
        for a,b in (("raw","platt"),("raw","isotonic"),("platt","isotonic")):
            na,nb = (f"{m}_{args.feature_set}_{c}" for c in (a,b))
            t = paired_intervals(y,preds[na],preds[nb],matches,args.n_bootstrap)
            t.insert(0,"comparison",f"{nb} minus {na}")
            tables.append(t)
    pd.concat(tables,ignore_index=True).to_csv(out/"calibration_comparison.csv",index=False)
    for m in ("lr","gbm"):
        reliability_plot(y,{n:preds[n] for n in names if n=="statsbomb" or n.startswith(m+"_")},
                         matches,out/f"reliability_{m}.png",args.n_bootstrap)
    print(summary.to_string(index=False))
    print(f"Saved extended validation to {out}")

if __name__ == "__main__":
    main()
