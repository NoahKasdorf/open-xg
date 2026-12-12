"""360 features from the frames BEFORE the shot, for the 360 study.

The _360 feature sets (features.py in this folder) use only the shot's own 360 frame. That is
the same moment as the event freeze frame, which every shot already has, so it is a second,
noisier measurement of the same thing. What only 360 data has is the earlier frames of the
same possession (data/interim/360_frames.parquet, rel < 0). These features compare the
earlier frame closest to 1 s before the shot (0.5 to 3 s) with the shot's own frame, all
measured from where the shot was taken:

- t_def_cone_prev, t_def_5y_prev, t_vis_prev: defenders in the shooting cone, defenders
  within 5 yd of the shot spot, and the share of the goal visible from it, back then
- t_d_cone, t_d_5y, t_d_vis: how those changed by the time of the shot (defenders arriving)
- t_gk_move, t_gk_move_lat, t_gk_speed: how far, how far sideways and how fast the keeper
  moved in that time (is the keeper set?). Players are anonymous in 360 frames, so the keeper
  is the only one who can be followed from one frame to the next.
- t_prev_dt: seconds between the two frames

All are NaN for shots without their own 360 frame or without an earlier frame in range. Only
players the camera shows are in a frame, and the camera shows a different part of the pitch in
each one, so the changes mix how the players moved with how the camera moved.

    python -m src.study360.temporal

trains gradient boosting on base_ff plus these columns, with the hyperparameters already tuned
for gbm_base_ff (run src.gradient_boosting first), so the columns are the only difference.
It is calibrated like every other model and saves predictions/gbm_base_ff_temporal_*.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.data.features import (
    DEF_RADIUS,
    FEATURE_SETS,
    GK_RADIUS,
    GOAL_X,
    blocked_lines,
    distance,
    in_cone,
)
from src.dataset import DATA, ROOT, SHOTS, load_dataset, save_predictions

PREV_TARGET_S, PREV_MIN_S, PREV_MAX_S = 1.0, 0.5, 3.0
TEMPORAL = [
    "t_prev_dt",
    "t_def_cone_prev",
    "t_def_5y_prev",
    "t_vis_prev",
    "t_d_cone",
    "t_d_5y",
    "t_d_vis",
    "t_gk_move",
    "t_gk_move_lat",
    "t_gk_speed",
]


def temporal_features(shots, frames, players):
    """TEMPORAL for each shot. shots needs shot_id, x, y; frames and players are
    data/interim/360_frames.parquet (shot_id, rel, dt_s) and 360_players.parquet"""
    earlier = frames[(frames["rel"] < 0) & frames["dt_s"].between(PREV_MIN_S, PREV_MAX_S)]
    earlier = earlier.assign(k=(earlier["dt_s"] - PREV_TARGET_S).abs()).sort_values("k")
    prev = earlier.drop_duplicates("shot_id").set_index("shot_id")
    prev_rel, prev_dt = prev["rel"].to_dict(), prev["dt_s"].to_dict()

    rows_of = players.groupby(["shot_id", "rel"]).indices
    x, y = players["x"].to_numpy(), players["y"].to_numpy()
    team, keeper, actor = (
        players[c].to_numpy() for c in ["shooting_team", "keeper", "actor"]
    )

    def goalkeeper(i):
        """the defending keeper in these rows (the one nearest the goal), or None"""
        g = i[~team[i] & keeper[i]]
        return g[np.argmin(distance(x[g], y[g]))] if len(g) else None

    def situation(defenders, gk, sx, sy):
        """defenders in the cone, defenders within 5 yd, share of the goal visible"""
        blocked = blocked_lines(x[defenders], y[defenders], DEF_RADIUS, sx, sy)
        if gk is not None:
            blocked |= blocked_lines(x[[gk]], y[[gk]], GK_RADIUS, sx, sy)
        return (
            in_cone(x[defenders], y[defenders], sx, sy).sum(),
            (np.hypot(x[defenders] - sx, y[defenders] - sy) <= 5).sum(),
            1 - blocked.mean(),
        )

    rows = []
    for shot_id, sx, sy in zip(
        shots["shot_id"], shots["x"].clip(upper=GOAL_X), shots["y"], strict=True
    ):
        now = rows_of.get((shot_id, 0))
        before = rows_of.get((shot_id, prev_rel.get(shot_id)))
        if now is None or before is None:
            rows.append({})
            continue
        dt = prev_dt[shot_id]
        gk_now, gk_before = goalkeeper(now), goalkeeper(before)
        # the shooter (the shot frame's actor) is left out, as in a freeze frame
        cone_now, near_now, vis_now = situation(
            now[~team[now] & ~keeper[now] & ~actor[now]], gk_now, sx, sy
        )
        cone_before, near_before, vis_before = situation(
            before[~team[before] & ~keeper[before]], gk_before, sx, sy
        )
        f = {
            "t_prev_dt": dt,
            "t_def_cone_prev": cone_before,
            "t_def_5y_prev": near_before,
            "t_vis_prev": vis_before,
            "t_d_cone": cone_now - cone_before,
            "t_d_5y": near_now - near_before,
            "t_d_vis": vis_now - vis_before,
        }
        if gk_now is not None and gk_before is not None:
            move = np.hypot(x[gk_now] - x[gk_before], y[gk_now] - y[gk_before])
            f["t_gk_move"] = move
            f["t_gk_move_lat"] = abs(y[gk_now] - y[gk_before])
            f["t_gk_speed"] = move / dt
        rows.append(f)
    return pd.DataFrame(rows, index=shots.index, columns=TEMPORAL).astype(float)


def add_temporal_columns(X, meta, interim=DATA / "interim"):
    """X (from load_dataset) plus the TEMPORAL columns for the shots in meta"""
    xy = meta[["shot_id"]].merge(
        pd.read_parquet(SHOTS, columns=["shot_id", "x", "y"]), on="shot_id", how="left"
    )
    xy.index = X.index
    frames = pd.read_parquet(interim / "360_frames.parquet", columns=["shot_id", "rel", "dt_s"])
    players = pd.read_parquet(interim / "360_players.parquet")
    keep = set(xy["shot_id"])
    t = temporal_features(
        xy, frames[frames["shot_id"].isin(keep)], players[players["shot_id"].isin(keep)]
    )
    return pd.concat([X, t], axis=1)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


if __name__ == "__main__":
    models = ROOT / "models"
    tuned = joblib.load(models / "gbm_base_ff.joblib")["model"]
    columns = FEATURE_SETS["base_ff"] + TEMPORAL

    data = {}
    for split in ["train", "valid", "test"]:
        X, y, meta = load_dataset(split, feature_set="base_ff")
        data[split] = (add_temporal_columns(X, meta)[columns], y, meta)
    X_train, y_train, meta_train = data["train"]
    X_valid, y_valid, meta_valid = data["valid"]
    X_test, _, meta_test = data["test"]
    print(
        f"train shots with the temporal features: {X_train['t_prev_dt'].notna().sum()}"
        f" of {meta_train['has_360'].sum()} with 360 data"
    )

    # same hyperparameters as gbm_base_ff, so the extra columns are the only difference
    model = clone(tuned).fit(X_train, y_train)
    valid_raw = model.predict_proba(X_valid)[:, 1]
    test_raw = model.predict_proba(X_test)[:, 1]
    print(f"Valid log-loss (uncalibrated): {log_loss(y_valid, valid_raw):.4f}")

    # calibrated on valid exactly like src/gradient_boosting.py
    platt = LogisticRegression(penalty=None, max_iter=1000)
    platt.fit(logit(valid_raw).reshape(-1, 1), y_valid)
    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(valid_raw, y_valid)
    for split, raw, meta in [("valid", valid_raw, meta_valid), ("test", test_raw, meta_test)]:
        predictions = {
            "raw": raw,
            "platt": platt.predict_proba(logit(raw).reshape(-1, 1))[:, 1],
            "isotonic": isotonic.predict(raw),
        }
        for method, p in predictions.items():
            save_predictions(
                meta["shot_id"],
                np.clip(p, 1e-6, 1 - 1e-6),
                f"gbm_base_ff_temporal_{method}_{split}",
            )
    joblib.dump(
        {"model": model, "platt": platt, "isotonic": isotonic},
        models / "gbm_base_ff_temporal.joblib",
    )
    print("Completed: base_ff_temporal")
