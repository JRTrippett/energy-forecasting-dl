# Report numbers, part B: the live scoring window from the bucket's own forecast log (forecasts_master.csv),
# scored the leaderboard's way: CRPS = (0.5|a-m| + 0.1 width + outside)/1.5, skill vs same hour yesterday,
# averaged over the 1-6, 7-12, 13-18, 19-24 hours-ahead blocks.
import json, numpy as np, pandas as pd
D = "data5509"
OUT = "fork5509/final_model/report"
import os; os.makedirs(OUT, exist_ok=True)
f = pd.read_csv(f"{D}/forecasts_master.csv", parse_dates=["issued_at_utc", "target_hour_utc"])
f = f[f.range_method == "lstm_quantiles_pooled"].dropna(subset=["predicted_low_mw", "predicted_high_mw"])
f = f.sort_values("issued_at_utc").drop_duplicates(["target_hour_utc", "lead_hours"], keep="first")
load = pd.read_csv(f"{D}/ct_load_5min_hourly_master.csv", parse_dates=["hour_utc"]).set_index("hour_utc")["load_mw_5min_avg"]
load = load[~load.index.duplicated()].sort_index()
start = pd.Timestamp("2026-11-30 05:00", tz="UTC")          # Mon Nov 30, 12:00 AM Eastern
f = f[(f.target_hour_utc >= start) & f.target_hour_utc.isin(load.index)].copy()
f["actual"] = load.reindex(f.target_hour_utc).values
f["yday"] = load.reindex(f.target_hour_utc - pd.Timedelta(hours=24)).values
f = f.dropna(subset=["actual", "yday"])
lo, m, hi, a = f.predicted_low_mw, f.predicted_load_mw, f.predicted_high_mw, f.actual
f["crps"] = (0.5 * (a - m).abs() + 0.1 * (hi - lo) + (lo - a).clip(lower=0) + (a - hi).clip(lower=0)) / 1.5
f["base"] = (f.actual - f.yday).abs()
f["err"] = m - a
f["inside"] = (a >= lo) & (a <= hi)
f["block"] = pd.cut(f.lead_hours, [0, 6, 12, 18, 24], labels=False)
skill = np.mean([1 - g.crps.mean() / g.base.mean() for _, g in f.groupby("block")])
iso = pd.read_csv(f"{D}/isone_ct_forecast_master.csv", parse_dates=["issued_at_utc", "target_hour_utc"])
iso = iso.sort_values("issued_at_utc").drop_duplicates("target_hour_utc", keep="last")
iso = iso[iso.target_hour_utc.isin(f.target_hour_utc.unique())]
iso_err = (iso.set_index("target_hour_utc").isone_forecast_mw - load.reindex(iso.target_hour_utc).values)
summary = {"first_target": str(f.target_hour_utc.min()), "last_target": str(f.target_hour_utc.max()),
           "hours": int(f.target_hour_utc.nunique()), "rows": len(f), "skill": round(skill, 3),
           "crps": round(f.crps.mean(), 1), "avg_miss": round(f.err.abs().mean(), 1), "bias": round(f.err.mean(), 1),
           "inside_pct": round(100 * f.inside.mean(), 1), "width": round((hi - lo).mean()),
           "yday_avg_miss": round(f.base.mean(), 1), "iso_avg_miss_latest_issue": round(iso_err.abs().mean(), 1),
           "by_block": {int(b): {"crps": round(g.crps.mean(), 1), "inside": round(100 * g.inside.mean(), 1),
                                 "width": round((g.predicted_high_mw - g.predicted_low_mw).mean())} for b, g in f.groupby("block")}}
print(json.dumps(summary, indent=1))
f.to_csv(f"{OUT}/live_forecasts_scored.csv", index=False)
# biggest misses: per target hour, mean error over all leads that forecast it
obs = pd.read_csv(f"{D}/bdl_weather_obs_master.csv", parse_dates=["hour_utc"]).drop_duplicates("hour_utc").set_index("hour_utc")
hr = f.groupby("target_hour_utc").agg(mean_err=("err", "mean"), actual=("actual", "first"), n=("err", "size"),
                                     inside=("inside", "mean")).reset_index()
hr["local"] = hr.target_hour_utc.dt.tz_convert("America/New_York").dt.strftime("%a %b %d, %-I %p")
hr["temp_f"] = obs.temp_f.reindex(hr.target_hour_utc).values
hr = hr.sort_values("mean_err")
print("\nBIGGEST UNDER (forecast too low):\n", hr.head(5).round(1).to_string(index=False))
print("\nBIGGEST OVER (forecast too high):\n", hr.tail(5).round(1).to_string(index=False))
hr.to_csv(f"{OUT}/live_hourly_errors.csv", index=False)
# error by local hour of day
f["local_hour"] = f.target_hour_utc.dt.tz_convert("America/New_York").dt.hour
print("\nmean error by local hour:\n", f.groupby("local_hour").err.mean().round(0).to_string())
