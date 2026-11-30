# What the live 5509 model actually forecast vs what happened: bias, coverage, CRPS by hours ahead and local hour.
import numpy as np, pandas as pd

D = "data5509"
f = pd.read_csv(f"{D}/forecasts_master.csv")
f["issued_at_utc"] = pd.to_datetime(f["issued_at_utc"], utc=True)
f["target_hour_utc"] = pd.to_datetime(f["target_hour_utc"], utc=True)
f = f[f["issued_at_utc"] >= pd.Timestamp("2026-11-24 23:00", tz="UTC")]          # the ensemble went live 5:47 PM ET Nov 24
load = pd.concat([pd.read_csv(p, parse_dates=["hour_utc"]).set_index("hour_utc")["load_mw_5min_avg"]
                  for p in [f"{D}/ct_load_5min_hourly_master.csv", "data5512/ct_load_5min_hourly_master.csv"]])
load = load[~load.index.duplicated(keep="first")].sort_index()
f["act"] = load.reindex(f["target_hour_utc"]).values
f = f.dropna(subset=["act", "predicted_low_mw"])
lo, mid, hi, a = f.predicted_low_mw, f.predicted_load_mw, f.predicted_high_mw, f.act
f["err"] = mid - a
f["inside"] = (a >= lo) & (a <= hi)
f["width"] = hi - lo
f["crps"] = (0.5 * (a - mid).abs() + 0.1 * (hi - lo) + (lo - a).clip(lower=0) + (a - hi).clip(lower=0)) / 1.5
loc = f["target_hour_utc"].dt.tz_convert("America/New_York")
f["hour"] = loc.dt.hour
f["day"] = loc.dt.date
f["block"] = pd.cut(f.lead_hours, [0, 6, 12, 18, 24], labels=["1-6", "7-12", "13-18", "19-24"])
print("range_method:", f.range_method.value_counts().to_dict())
print("ALL:", f[["err", "crps", "inside", "width"]].mean().round(2).to_dict(), "n", len(f))
tg = f.day.astype(str).isin(["2026-11-26", "2026-11-27"])
print("no Thanksgiving Thu/Fri:", f[~tg][["err", "crps", "inside", "width"]].mean().round(2).to_dict())
print(f[~tg].groupby("block", observed=True)[["err", "crps", "inside", "width"]].mean().round(2).to_string())
print(f[~tg].groupby("hour")[["err", "inside", "width"]].mean().round(1).T.to_string())
print(f.groupby("day")[["err", "crps", "inside", "width"]].mean().round(1).to_string())
