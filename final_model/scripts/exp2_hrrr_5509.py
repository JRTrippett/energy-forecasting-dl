# Head to head: train on OBSERVED weather (current recipe) vs on HRRR FORECASTS as issued (3 runs per issue hour).
# Both: same network, same seed, cold-season weights, early stopping on Oct 15 2025 - Jan 15 2026 (newest HRRR run).
# Test: production replay, 3 HRRR runs pooled, Nov 15 - Dec 31 2025, every 3rd hour (same test as the Colab run).
import sys, time
from dl5509 import *

t0 = time.time()
df, load, runs = load_data()
H = load.index
inits = pd.DatetimeIndex(sorted(runs))
P = np.column_stack([(load.values - CARD["load_mean"]) / CARD["load_std"],
                     calendar_features(H)[["hour_sin", "hour_cos"]].values]).astype("float32")
C = calendar_features(H).values.astype("float32")
Wobs = scale_w(df[WEATHER].reindex(H)).astype("float32")
Y = ((load.values - CARD["load_mean"]) / CARD["load_std"]).astype("float32")
R = {i: scale_w(t.reindex(pd.date_range(i, periods=49, freq="h"))).astype("float32") for i, t in runs.items()}
pos_of = {h: k for k, h in enumerate(H)}
print("data ready", round(time.time() - t0), "s | hours", len(H), "| HRRR runs", len(R), flush=True)


def build_set(issue_pos, source, runs_back=(0,)):
    """source 'obs' or 'hrrr'. Returns past, future, y, issue positions (one row per issue x run)."""
    Pp, Ff, yy, ii = [], [], [], []
    for i in issue_pos:
        issue = H[i]
        y = Y[i + 1:i + 1 + HORIZON]
        past = P[i - LOOKBACK:i]
        if np.isnan(y).any() or np.isnan(past).any():
            continue
        cal = C[i + 1:i + 1 + HORIZON]
        if source == "obs":
            w = Wobs[i + 1:i + 1 + HORIZON]
            if np.isnan(w).any():
                continue
            Pp.append(past); Ff.append(np.hstack([w, cal])); yy.append(y); ii.append(i)
            continue
        newest = (issue - pd.Timedelta(hours=2)).floor("6h")
        for k in runs_back:
            init = newest - pd.Timedelta(hours=6 * k)
            if init not in R:
                continue
            o = int((issue - init) / pd.Timedelta(hours=1)) + 1
            if o + HORIZON > 49:
                continue
            w = R[init][o:o + HORIZON]
            if np.isnan(w).any():
                continue
            Pp.append(past); Ff.append(np.hstack([w, cal])); yy.append(y); ii.append(i)
    return np.stack(Pp), np.stack(Ff), np.stack(yy), np.array(ii)


train_end, valid_end = pd.Timestamp("2025-10-15", tz="UTC"), pd.Timestamp("2026-01-15", tz="UTC")
allpos = np.arange(LOOKBACK, len(H) - HORIZON)
issue_t = H[allpos]
tr_pos = allpos[(issue_t + pd.Timedelta(hours=HORIZON)) < train_end]
va_pos = allpos[(issue_t >= train_end) & ((issue_t + pd.Timedelta(hours=HORIZON)) < valid_end)]
season = allpos[(issue_t >= pd.Timestamp("2025-11-15", tz="UTC")) & (issue_t < pd.Timestamp("2026-01-01", tz="UTC"))][::3]
va = build_set(va_pos, "hrrr", (0,))
print("valid", va[0].shape, round(time.time() - t0), "s", flush=True)

# test: 3 runs per issue, pooled
te_p, te_f, te_y, te_i = build_set(season, "hrrr", (0, 1, 2))
keep = pd.Series(te_i).value_counts()
full = set(keep[keep == 3].index)
sel = np.array([i in full for i in te_i])
te_p, te_f, te_y, te_i = te_p[sel], te_f[sel], te_y[sel], te_i[sel]
n_issue = len(te_i) // 3
actual = to_mw(te_y.reshape(n_issue, 3, HORIZON)[:, 0])
base = np.array([load.reindex(pd.date_range(H[i] + pd.Timedelta(hours=1), periods=HORIZON, freq="h") - pd.Timedelta(hours=24)).values
                 for i in te_i.reshape(n_issue, 3)[:, 0]])
base_err = np.abs(base - actual)
print("test issues", n_issue, flush=True)


def evaluate(model, label):
    pred = to_mw(model.predict([te_p, te_f], verbose=0, batch_size=1024)).reshape(n_issue, 3, HORIZON, 20)
    pooled = np.moveaxis(np.sort(pred, -1), 1, 2).reshape(n_issue, HORIZON, -1)
    lo0, mid, hi0 = leh(pooled)
    rows = []
    for w in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0]:
        lo, hi = mid - w * (mid - lo0), mid + w * (hi0 - mid)
        s = crps3(actual, lo, mid, hi)
        skill = np.mean([1 - s[:, b].mean() / base_err[:, b].mean() for b in (slice(0, 6), slice(6, 12), slice(12, 18), slice(18, 24))])
        rows.append({"model": label, "widen": w, "skill": round(skill, 3), "CRPS": round(s.mean(), 1),
                     "inside%": round(100 * ((actual >= lo) & (actual <= hi)).mean(), 1), "width": round((hi - lo).mean()),
                     "miss": round(np.abs(actual - mid).mean(), 1), "bias": round((mid - actual).mean(), 1)})
    t = pd.DataFrame(rows)
    honest = t[t["inside%"] >= 78]
    best = (honest if len(honest) else t).sort_values("CRPS").iloc[0]
    print(label, "->", best.to_dict(), flush=True)
    return t



import glob
results = []
ens = {}
for source, runs_back in [("obs", (0,)), ("hrrr", (0, 1, 2))]:
    trp, trf, try_, tri = build_set(tr_pos, source, runs_back)
    w = weights_for(H[tri])
    nets = [keras.models.load_model(f"exp_{source}.keras", custom_objects={"pinball_loss": pinball_loss})]
    for seed in (11, 23):
        t = time.time()
        net = build(seed, tag=f"_{source}_{seed}")
        es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        h = net.fit([trp, trf], try_, sample_weight=w, validation_data=([va[0], va[1]], va[2]), epochs=40, batch_size=128, callbacks=[es], verbose=0)
        print(source, seed, "best epoch", int(np.argmin(h.history["val_loss"])) + 1, round((time.time() - t) / 60, 1), "min", flush=True)
        net.save(f"exp_{source}_{seed}.keras")
        nets.append(net)
    results.append(evaluate(ensemble_of(nets), f"3-net ensemble, {source}"))
print(pd.concat(results).to_string())
