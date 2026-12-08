"""Generate a simulated weekly marketing dataset for a regional health system.

The data are SIMULATED with known "true" channel effects, so the model's
results can be checked against the truth. Run: python generate_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
weeks = pd.date_range("2023-01-02", periods=156, freq="W-MON")
n = len(weeks)

channels = ["paid_search", "paid_social", "display", "email", "tv_radio"]
# Typical weekly spend (USD) and on/off flighting patterns
base_spend = {"paid_search": 42000, "paid_social": 28000, "display": 18000,
              "email": 4000, "tv_radio": 55000}

spend = {}
for ch in channels:
    s = base_spend[ch] * rng.lognormal(0, 0.45, n)
    if ch == "tv_radio":            # TV/radio runs in flights: ~6 weeks on, 6 off
        s = s * (np.arange(n) // 6 % 2 == 0)
    if ch in ("display", "paid_social"):  # paused in some weeks (budget tests, creative refresh)
        s = s * (rng.random(n) > 0.2)
    spend[ch] = np.round(s, 0)
df = pd.DataFrame({"week": weeks, **{f"{c}_spend": spend[c] for c in channels}})

# Controls: flu season index (winter peaks) and holiday weeks
woy = df["week"].dt.isocalendar().week.astype(int).values
df["flu_index"] = np.round(np.clip(np.cos(2 * np.pi * (woy - 2) / 52), 0, None) + rng.normal(0, 0.05, n), 3)
df["holiday_week"] = df["week"].dt.strftime("%m-%d").between("12-20", "12-31").astype(int) | \
                     ((df["week"].dt.month == 11) & (df["week"].dt.day >= 22)).astype(int)

# TRUE data-generating process (kept for validation only)
TRUE = {  # decay = adstock carryover, half = half-saturation spend, beta = max weekly appointments
    "paid_search": dict(decay=0.20, half=45000, beta=520),
    "paid_social": dict(decay=0.40, half=35000, beta=300),
    "display":     dict(decay=0.30, half=30000, beta=120),
    "email":       dict(decay=0.10, half=5000,  beta=160),
    "tv_radio":    dict(decay=0.60, half=90000, beta=380),
}

def adstock(x, decay):
    out = np.zeros_like(x, dtype=float)
    for t in range(len(x)):
        out[t] = x[t] + (decay * out[t - 1] if t else 0)
    return out

def hill(x, half, shape=1.0):
    return x**shape / (x**shape + half**shape)

media = np.zeros(n)
for ch, p in TRUE.items():
    media += p["beta"] * hill(adstock(df[f"{ch}_spend"].values, p["decay"]), p["half"])

trend = np.linspace(0, 120, n)                      # slow organic growth
season = 90 * np.sin(2 * np.pi * (woy - 10) / 52)   # spring/fall demand cycle
appts = 1800 + trend + season + 150 * df["flu_index"] - 260 * df["holiday_week"] + media
df["new_patient_appointments"] = np.round(appts + rng.normal(0, 45, n)).astype(int)

df.to_csv("data/weekly_marketing_data.csv", index=False)
pd.DataFrame(TRUE).T.to_csv("data/true_parameters.csv")
print(df.shape, "rows written to data/weekly_marketing_data.csv")
