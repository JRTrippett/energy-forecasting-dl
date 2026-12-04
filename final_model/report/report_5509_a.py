# Report figures, part A: loss curve (seed 5509, HRRR training, early stopping) and permutation importance
# on the held-out Nov 15 - Dec 31 2025 test (3 HRRR runs pooled, widen 1.2). Same setup as exp_hrrr_5509.py.
import json
src = open("exp_hrrr_5509.py").read().split("results = []")[0]
exec(src)

trp, trf, try_, tri = build_set(tr_pos, "hrrr", (0, 1, 2))
w = weights_for(H[tri])
net = build(5509, tag="_report")
es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
h = net.fit([trp, trf], try_, sample_weight=w, validation_data=([va[0], va[1]], va[2]), epochs=40, batch_size=128,
            callbacks=[es], verbose=0)
hist = pd.DataFrame({"epoch": np.arange(1, len(h.history["loss"]) + 1), "train_loss": h.history["loss"],
                     "val_loss": h.history["val_loss"]})
hist.to_csv("report_loss_curve.csv", index=False)
print(hist.round(4).to_string(), flush=True)
print("best epoch", int(hist.val_loss.idxmin()) + 1, flush=True)

WIDEN = 1.2


def score(pp, ff):
    pred = to_mw(net.predict([pp, ff], verbose=0, batch_size=1024)).reshape(n_issue, 3, HORIZON, 20)
    pooled = np.moveaxis(np.sort(pred, -1), 1, 2).reshape(n_issue, HORIZON, -1)
    lo0, mid, hi0 = leh(pooled)
    lo, hi = mid - WIDEN * (mid - lo0), mid + WIDEN * (hi0 - mid)
    s = crps3(actual, lo, mid, hi)
    skill = np.mean([1 - s[:, b].mean() / base_err[:, b].mean() for b in (slice(0, 6), slice(6, 12), slice(12, 18), slice(18, 24))])
    return s.mean(), skill


base_crps, base_skill = score(te_p, te_f)
print("test 2025 single net: CRPS", round(base_crps, 1), "skill", round(base_skill, 3), flush=True)
groups = {"Temperature": ("f", [0]), "Dew point": ("f", [1]), "Humidity": ("f", [2]), "Wind": ("f", [3]),
          "Cloud cover": ("f", [4]), "Hour of day": ("f", [5, 6]), "Day of week / weekend": ("f", [7, 8, 11]),
          "Time of year": ("f", [9, 10]), "Holiday flag": ("f", [12]), "Past week of load": ("p", [0])}
rng = np.random.default_rng(0)
rows = []
for name, (part, cols) in groups.items():
    deltas = []
    for rep in range(3):
        perm = rng.permutation(n_issue)
        idx = (perm[:, None] * 3 + np.arange(3)[None, :]).ravel()   # shuffle issues, keep the 3 runs together
        pp, ff = te_p.copy(), te_f.copy()
        if part == "f":
            ff[:, :, cols] = te_f[idx][:, :, cols]
        else:
            pp[:, :, cols] = te_p[idx][:, :, cols]
        deltas.append(score(pp, ff)[0] - base_crps)
    rows.append({"input": name, "crps_increase_mw": round(float(np.mean(deltas)), 1)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).sort_values("crps_increase_mw", ascending=False).to_csv("report_perm_importance.csv", index=False)
print("done")
