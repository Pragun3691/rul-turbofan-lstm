# Remaining Useful Life (RUL) Prediction of Turbofan Engines

Predicting how many operating cycles a jet engine has left before failure, using a **stacked LSTM** on NASA's C-MAPSS FD001 dataset — with **uncertainty estimates via Monte Carlo Dropout**, because a maintenance engineer needs to know *how confident* the model is, not just a number.

> Course team project (5 members) at Thapar Institute. I designed and implemented the complete pipeline — preprocessing, feature selection, model, custom loss, uncertainty estimation, and evaluation.

## Results — 100 held-out test engines

| Metric | Score |
|---|---|
| RMSE | **13.74 cycles** |
| MAE | 10.14 cycles |
| R² | 0.882 |
| NASA scoring function | 240.7 |

![RUL predictions with 95% confidence bands](assets/mc_dropout_confidence.png)

A `SimpleRNN` baseline trained under identical conditions converged far slower and to a much higher loss — the vanishing-gradient problem in action over 30-cycle sequences (comparison curves in the notebook).

## The problem

Aircraft engines fail without warning; fixed-schedule maintenance is either wasteful (replacing healthy parts) or too late. Given a stream of 21 sensor readings per operating cycle, predict the Remaining Useful Life — a regression task on multivariate time series.

**Data:** NASA C-MAPSS FD001 — 100 run-to-failure training engines, 100 truncated test engines with ground-truth RUL. Download `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` from the NASA Prognostics Center of Excellence data repository (also mirrored on Kaggle as "NASA CMAPSS").

## Pipeline

1. **Cleaning** — drop two all-NaN columns; name columns `unit`, `cycle`, `setting1–3`, `sensor1–21`.
2. **Label engineering** — `RUL = max_cycle − cycle`, then **piecewise-capped at 125**. Engines show no measurable degradation early in life, so uncapped linear labels force the model to distinguish identical-looking healthy states. Capping was the single biggest accuracy improvement.
3. **Leakage-safe split** — 80/20 train/validation split **by whole engines**, not rows. Random row splits would put cycles from the same engine on both sides.
4. **Sensor selection** — `VarianceThreshold(0.001)` removes flat sensors (threshold tuned experimentally: 0.01 pushed RMSE from ~13 to ~17), plus manual removal of one highly correlated sensor (`sensor9`). Final input: 17 features (3 settings + 14 sensors).
5. **Scaling** — `MinMaxScaler` fit on **training engines only**, applied everywhere.
6. **Windowing** — sliding windows of 30 consecutive cycles → tensors of shape `(samples, 30, 17)`. Test engines use their last 30 cycles (zero-padded if shorter).

## Model

```
LSTM(64, return_sequences=True) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(1)
```

Trained with Adam, batch 32, up to 50 epochs, `EarlyStopping(patience=10, restore_best_weights=True)` and `ReduceLROnPlateau`.

**Custom asymmetric loss.** Standard MSE treats over- and under-estimation equally, but predicting failure *too late* is catastrophic in aerospace while *too early* just wastes a part. The loss mirrors NASA's official scoring function: over-estimates of RUL are penalized as `exp(diff/10) − 1`, under-estimates as `exp(−diff/13) − 1`.

![Training vs validation loss](assets/training_loss.png)

## Uncertainty via Monte Carlo Dropout

Dropout stays **active at inference** (`model(X, training=True)`); 50 stochastic forward passes per engine give a distribution of predictions. Mean = final prediction, standard deviation = model confidence, ±2σ = the 95% band in the plot above. Wide band = "inspect this engine manually."

![Predicted vs actual RUL](assets/pred_vs_actual_scatter.png)

## Run it

```bash
pip install -r requirements.txt
# place the three FD001 .txt files next to the notebook
jupyter notebook notebook/RUL_prediction_LSTM.ipynb
```

Or open the notebook in Google Colab and upload the three data files — trains in a few minutes on a free GPU.

## Known limitations & next steps

- **Target misalignment (~1 cycle):** training windows predict the RUL of the cycle *after* the window, while test windows predict the *last in-window* cycle. Small but real — fixing it is the first item on the roadmap.
- Only FD001 (single operating condition, single fault mode). FD002–FD004 introduce multiple regimes and are meaningfully harder.
- No systematic hyperparameter search — architecture and thresholds were tuned manually.
- Planned: a small Streamlit demo that takes a sensor-history CSV and returns predicted RUL with a confidence band.

## Author

**Pragun Aggarwal** — B.Tech CSE, Thapar Institute of Engineering and Technology
GitHub: [@Pragun3691](https://github.com/Pragun3691) · pragunaggarwal36@gmail.com
