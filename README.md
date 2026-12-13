# open-xg

An open, calibrated expected goals (xG) model built on StatsBomb's open data. On 19,863 shots from four competitions it never saw during training, it beats StatsBomb's own xG on log-loss and at ranking shots, and its probabilities are well calibrated.

<p>
  <a href="https://github.com/hudl/open-data"><img src="docs/img/statsbomb-logo.png" alt="StatsBomb" width="220"></a><br>
  <sub>Data: StatsBomb open data</sub>
</p>

An xG model gives every shot a probability of being a goal, based on things like where it was taken from, how, and where the keeper and defenders were. Everything here is open: the code, the trained models, and the full evaluation. You build the data yourself from StatsBomb's public files.

**[Download the trained models](https://github.com/NoahKasdorf/open-xg/releases/latest)** · [Full results](results/test_report.md) · [The data in detail](docs/Data.md)

## Results

We held out four whole competitions as the test set: Serie A, the men's Euros, the Women's World Cup and the NWSL. Nothing from them was used for training, tuning or calibration, and the test set was scored once, at the end.

| | log-loss | Brier score | AUC | calibration slope |
|---|---:|---:|---:|---:|
| StatsBomb xG | 0.2363 | 0.0655 | 0.812 | 1.04 |
| **open-xg, gradient boosting** | **0.2325** | **0.0653** | **0.822** | **1.00** |
| open-xg, logistic regression | 0.2342 | 0.0656 | 0.817 | 1.00 |

Lower is better for log-loss and Brier score, higher is better for AUC, and a calibration slope of 1 means the probabilities are neither too extreme nor too timid. Both open-xg models are calibrated with Platt scaling.

- **Gradient boosting beats StatsBomb's xG on log-loss** by 0.0038 (95% interval 0.0014 to 0.0063, from a bootstrap over matches) and ranks shots better (AUC 0.822 vs 0.812). The two tie on Brier score. Logistic regression is level with StatsBomb.
- **Every layer of information helps.** With location alone, test log-loss is 0.2614. Adding how the shot was taken and how the chance came about brings it to 0.2433. Adding the freeze frame, where the keeper and defenders were at the moment of the shot, brings it to 0.2325. Without the freeze frame, the model is worse than StatsBomb's xG.
- **The model doesn't need the hand-tagged flags.** StatsBomb's `one_on_one` and `open_goal` are tagged from video by someone who can see how the shot ended, so they might leak the outcome. Dropping them changes log-loss by 0.0001, and the headline model above is the one without them.
- **StatsBomb 360 data doesn't help beyond the freeze frame.** On the 4,036 test shots with 360 data, adding features from the shot's 360 frame or from the frames before the shot doesn't improve accuracy or calibration. The 360 frame measures the same moment as the freeze frame, only less precisely. Only about 3,000 training shots have 360 data, which is probably too few to learn much from the moments before the shot.

![Calibration on test](results/calibration_test.png)

The full tables are in [results/test_report.md](results/test_report.md): every model and feature set, the ablation, the 360 study, and breakdowns by competition, gender and data version.

## How it works

```mermaid
flowchart TD
    raw["StatsBomb open data<br/>3,961 matches, 1958 to 2025"] --> build["Extract every shot and its features<br/>src/data/"]
    build --> table["Shot table<br/>100,864 shots"]
    table --> split{"Split by whole competitions"}
    split -- "train: 17 competitions" --> fit["Fit logistic regression<br/>and gradient boosting"]
    split -- "valid: 3 competitions" --> cal["Calibrate<br/>Platt scaling, isotonic regression"]
    fit --> cal
    cal --> predict["Predict"]
    split -- "test: 4 competitions" --> predict
    predict --> evaluate["Compare with StatsBomb's xG<br/>src/evaluate.py"]
```

The data is split by whole competitions rather than at random, so the test score reflects leagues and tournaments the model has never seen. Features come in nested sets, so every result says exactly what it used:

- `geometry`: distance, angle and position. The classic baseline.
- `base`: adds body part, technique, shot type, play pattern, flags like first-time and under pressure, the pass before the shot, rebounds and possession context.
- `base_ff`: adds the freeze frame: the keeper's position, defenders in the shooting cone, and how much of the goal is visible.
- `base_ff_no_tags`: `base_ff` without the two hand-tagged flags. This is the headline model.
- `_360` versions and `src/study360/temporal.py`: the 360 study.

[docs/Data.md](docs/Data.md) covers the data in detail: how the shot table is built, every feature, the splits, and the quirks of StatsBomb's data worth knowing about.

## Running it

You need Python 3.10 or newer (we used 3.12) and about 15 GB of disk space for StatsBomb's raw files. To reproduce everything, from downloading the data to the results in this README:

```
pip install -r requirements.txt
./run.sh all
```

Or one step at a time:

```
./run.sh download    # StatsBomb's files into data/raw/ (about 15 GB)
./run.sh data        # build the shot table, data/shots.parquet (a few minutes)
./run.sh models      # train and calibrate every model (a few minutes)
./run.sh evaluate    # score every model on test and write results/
```

On Windows, run `run.sh` in Git Bash. Without it, run the Python commands the script runs: `python -m src.data.download`, `python -m src.data.build`, `python -m src.model`, `python -m src.gradient_boosting`, `python -m src.study360.temporal` and `python -m src.evaluate --test`. The download skips files it already has, so it can be restarted if it stops.

Each model script trains one model per feature set on train and calibrates it on valid. It saves the model with its calibrators to `models/` and its predictions to `predictions/`. `python -m src.evaluate` without `--test` scores valid only. Use it to compare models while you work, and keep test for the end.

## Using a trained model

The trained models are attached to the [latest release](https://github.com/NoahKasdorf/open-xg/releases/latest), so you don't have to train them yourself. Unzip the file in the repo root, which creates `models/`. The models need scikit-learn 1.8. Each file holds the model and its two calibrators. To get calibrated xG values for shots:

```python
import joblib
import numpy as np
from src.dataset import load_dataset

m = joblib.load("models/gbm_base_ff_no_tags.joblib")
X, y, meta = load_dataset("test", feature_set="base_ff_no_tags")

raw = np.clip(m["model"].predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
xg = m["platt"].predict_proba(np.log(raw / (1 - raw)).reshape(-1, 1))[:, 1]
```

The Platt calibrator takes the log-odds of the raw prediction, not the probability itself. `m["isotonic"].predict(raw)` gives the isotonic version.

## Limitations

- **The model predicts slightly too many goals on the test competitions:** 9.5% against 8.7% actual. The test competitions score less than the validation ones the calibrator learned from. StatsBomb's xG is closer here, at 8.9%.
- **It's weaker on StatsBomb's oldest data format** (version 1.0.2, about 1,000 test shots), where shot locations are recorded less precisely. It does slightly worse than StatsBomb's xG there, though the difference isn't significant.
- **StatsBomb doesn't publish what its own xG model was trained on.** If that included these test matches, the comparison favours StatsBomb.
- **Only about 10% of shots have 360 data,** so the 360 results come from a few thousand shots.

## Repository layout

```
run.sh                 runs the whole project, or one step of it
src/data/              download StatsBomb's files and build data/shots.parquet
src/dataset.py         load_dataset and save_predictions, shared by every model
src/model.py           logistic regression
src/gradient_boosting.py  gradient boosting
src/study360/          360 features: the shot's own 360 frame, and the frames before it
src/evaluate.py        scores every model against the goals and StatsBomb's xG
results/               reports, tables and calibration plots
docs/Data.md           the data in detail
```

`data/`, `predictions/` and `models/` are created when you run the code and are not in git.

## License and data

The code is under the [MIT license](LICENSE).

The data is StatsBomb's and isn't included here. You download it yourself from [hudl/open-data](https://github.com/hudl/open-data), under StatsBomb's terms. In short, it's for research and not for commercial use, and anything you publish from it should name StatsBomb as the source and show their logo. The StatsBomb logo belongs to StatsBomb and isn't covered by this repo's license.
