import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "fork5509/final_model/report"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
BLUE, ORANGE, GREY = "#2a6fb0", "#d9822b", "#888888"

h = pd.read_csv("report_loss_curve.csv"); best = int(h.val_loss.idxmin()) + 1
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(h.epoch, h.train_loss, color=BLUE, marker="o", ms=3, label="Training loss")
ax.plot(h.epoch, h.val_loss, color=ORANGE, marker="o", ms=3, label="Validation loss (Oct 15 2025 - Jan 15 2026)")
ax.axvline(best, color=GREY, ls="--", lw=1); ax.text(best + 0.2, h.train_loss.max() * 0.9, f"best epoch {best}\n(weights restored)", color=GREY, fontsize=9)
ax.set_xlabel("Epoch"); ax.set_ylabel("Pinball loss (scaled load)"); ax.legend(frameon=False, fontsize=9)
ax.set_title("Training stopped when validation loss stopped improving", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_loss_curve.png"); plt.close(fig)

f = pd.read_csv(f"{OUT}/live_forecasts_scored.csv", parse_dates=["target_hour_utc"])
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.scatter(f.actual, f.predicted_load_mw, s=5, alpha=0.25, color=BLUE, lw=0)
lim = [min(f.actual.min(), f.predicted_load_mw.min()) - 50, max(f.actual.max(), f.predicted_load_mw.max()) + 50]
ax.plot(lim, lim, color=GREY, lw=1, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Actual load (MW)"); ax.set_ylabel("Expected (forecast) load (MW)")
ax.set_title(f"Live: every forecast, 1-24 h ahead ({len(f):,} points)", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_scatter.png"); plt.close(fig)

d = f[f.lead_hours == 24].sort_values("target_hour_utc")
t = d.target_hour_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.fill_between(t, d.predicted_low_mw, d.predicted_high_mw, color=BLUE, alpha=0.2, lw=0, label="80% range")
ax.plot(t, d.predicted_load_mw, color=BLUE, lw=1.2, label="Expected")
ax.plot(t, d.actual, color="black", lw=1.2, label="Actual")
ax.set_ylabel("Load (MW)"); ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
ax.set_title("Scoring week: forecast made 24 hours ahead vs actual (Eastern time)", fontsize=11, loc="left")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(f"{OUT}/fig_range_week.png"); plt.close(fig)

p = pd.read_csv("report_perm_importance.csv").sort_values("crps_increase_mw")
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(p.input, p.crps_increase_mw, color=BLUE)
for y, v in enumerate(p.crps_increase_mw): ax.text(v + 3, y, f"{v:.0f}", va="center", fontsize=9)
ax.set_xlabel("CRPS increase when the input is shuffled (MW)")
ax.set_title("Permutation importance, 2025 cold-season test", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_perm_importance.png"); plt.close(fig)

l = pd.read_csv("data5509/ct_load_5min_hourly_master.csv", parse_dates=["hour_utc"]).drop_duplicates("hour_utc").set_index("hour_utc")
f["lh"] = f.target_hour_utc.dt.tz_convert("America/New_York").dt.hour
f["pv"] = l.btm_pv_mw_avg.reindex(f.target_hour_utc).values
g = f.groupby("lh").agg(err=("err", "mean"), pv=("pv", "mean"))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(g.index, g.err, color=[ORANGE if v > 0 else BLUE for v in g.err])
ax.axhline(0, color=GREY, lw=1); ax.set_xlabel("Hour of day (Eastern)"); ax.set_ylabel("Avg error, forecast - actual (MW)")
ax2 = ax.twinx(); ax2.plot(g.index, g.pv, color="black", lw=1.5, label="Rooftop solar (MW)"); ax2.set_ylabel("Rooftop solar (MW)")
ax2.spines["top"].set_visible(False); ax2.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Live: over-forecasts land in sunny late mornings", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_error_by_hour.png"); plt.close(fig)
print("figures ok")
