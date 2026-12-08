# Marketing Mix Model: Healthcare Patient Acquisition

How many new-patient appointments does each marketing channel drive for a regional health system, and how should a fixed budget be split to get more appointments?

This project builds a **marketing mix model (MMM)** from scratch in Python on 156 weeks of simulated data across five channels: paid search, paid social, display, email, and TV/radio. It accounts for carryover (adstock), diminishing returns (saturation), seasonality, flu season and holidays. Because the data are simulated with known true effects, the project also checks where the model gets it right and where it does not.

![Model fit](images/fit.png)

## Results

| Metric | Value |
| --- | --- |
| Holdout error (last 26 weeks, MAPE) | 1.7% |
| Train R-squared | 0.89 |
| Share of appointments driven by marketing | 34% |
| Same-budget reallocation (model estimate) | +28 appointments a week (about +1,465 a year) |
| Same reallocation checked against true effects | +14 appointments a week |

![Channel efficiency](images/efficiency.png)

| Channel | Appointments per $1K (estimate) | 80% interval | True value |
| --- | --- | --- | --- |
| Email | 31.3 | 20.7 to 39.7 | 17.4 |
| Paid search | 9.5 | 7.7 to 10.5 | 6.3 |
| TV/radio | 5.9 | 5.5 to 6.3 | 5.1 |
| Paid social | 5.5 | 4.9 to 6.2 | 6.3 |
| Display | 1.5 | 0.8 to 2.2 | 3.1 |

**Recommendation:** move about half of display spend into email, paid social and TV/radio, keeping total spend flat.

**What the truth check shows:** the model ranks the top two channels correctly, but it overstates email and paid search and swaps TV/radio and paid social. The recommended budget still improves appointments against the true effects, but by about half of what the model predicts. This is why MMM estimates should be calibrated with experiments (geo or holdout tests) before large budget moves.

![Response curves](images/response_curves.png)

## Method

1. **Adstock:** geometric carryover, `effect_t = spend_t + decay x effect_(t-1)`.
2. **Saturation:** Hill curve, `spend / (spend + half_saturation)`.
3. **Regression:** ridge regression on transformed media plus trend, seasonality (sine/cosine), flu index and holiday controls; media effects constrained positive.
4. **Hyperparameters:** adstock decay and saturation point per channel found with SciPy `differential_evolution` within business-sensible ranges (TV carries over longer than email).
5. **Validation:** 26-week time-based holdout.
6. **Uncertainty:** moving-block bootstrap (8-week blocks, 300 resamples) for 80% intervals.
7. **Budget optimization:** SciPy SLSQP maximizes appointments with total spend fixed and each channel kept within 50% to 150% of current spend.

## Files

| File | What it does |
| --- | --- |
| `marketing_mix_model.ipynb` | Full analysis, with outputs |
| `generate_data.py` | Creates the simulated dataset and the true parameters |
| `data/weekly_marketing_data.csv` | 156 weeks of spend, controls and appointments |
| `data/true_parameters.csv` | True channel effects, used only for the final check |
| `images/` | Charts used in this README |

## Run it

```bash
pip install -r requirements.txt
python generate_data.py
jupyter notebook marketing_mix_model.ipynb
```

## Tools

Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Jupyter.

*Data are simulated for learning purposes; no real patient or company data are used.*
