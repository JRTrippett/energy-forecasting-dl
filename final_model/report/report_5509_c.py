# Sanity check on THIS month: live ensemble vs new ensemble, both fed the real NWS forecasts (Nov 4-29, newest
# forecast before each issue hour), production inputs. Every 2nd hour, no Thanksgiving Thu/Fri.
import sys
from dl5509 import *

_, load, _ = load_data()
wm = pd.read_csv(f"{D12}/bdl_weather_forecast_master.csv", parse_dates=["scraped_hour_utc", "target_hour_utc"]).sort_values("scraped_hour_utc")
issues = pd.date_range(wm.scraped_hour_utc.min().ceil("h") + pd.Timedelta(hours=1), pd.Timestamp("2026-11-29 04:00", tz="UTC"), freq="2h")
P, F, A, I = [], [], [], []
for issue in issues:
    newest = wm[wm.scraped_hour_utc <= issue].drop_duplicates("target_hour_utc", keep="last").set_index("target_hour_utc")
    tg = pd.date_range(issue + pd.Timedelta(hours=1), periods=HORIZON, freq="h")
    a = load.reindex(tg).values
    p, f = past_block(issue, load), future_block(issue, newest)
    if np.isnan(a).any() or np.isnan(p).any() or np.isnan(f).any():
        continue
    day = tg.tz_convert("America/New_York")[0].date()
    if str(day) in ("2026-11-26", "2026-11-27"):
        continue
    P.append(p); F.append(f); A.append(a); I.append(issue)
P, F, A = np.stack(P), np.stack(F), np.stack(A)
print("issues", len(I), I[0], "->", I[-1])
B = np.stack([load.reindex(pd.date_range(i + pd.Timedelta(hours=1), periods=HORIZON, freq="h") - pd.Timedelta(hours=24)).values for i in I])
for path, w in [("final_hrrr_ensemble.keras", 1.2)]:
    m = keras.models.load_model(path, compile=False)
    lo, mid, hi = leh(to_mw(m.predict([P, F], verbose=0, batch_size=512)))
    lo, hi = mid - w * (mid - lo), mid + w * (hi - mid)
    s = crps3(A, lo, mid, hi)
    print(f"{path:28s} widen {w}: CRPS {s.mean():.1f} | by block {[round(s[:, b].mean(), 1) for b in (slice(0,6), slice(6,12), slice(12,18), slice(18,24))]}"
          f" | inside {100 * ((A >= lo) & (A <= hi)).mean():.0f}% | width {(hi - lo).mean():.0f} | miss {np.abs(A - mid).mean():.1f} | bias {(mid - A).mean():+.1f}")
    be = np.abs(B - A); ok = ~np.isnan(be).any(1); s, be = s[ok], be[ok]; print("issues with baseline", ok.sum())
    print("skill", round(np.mean([1 - s[:, b].mean() / be[:, b].mean() for b in (slice(0,6), slice(6,12), slice(12,18), slice(18,24))]), 3))
