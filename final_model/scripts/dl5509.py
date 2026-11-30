# OPIM 5509: shared data + model code (same contract as forecast-24h-dl: make_inputs, card scaling, 20 percentiles).
import json, os, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, pandas as pd
import keras
from keras import layers
from pandas.tseries.holiday import USFederalHolidayCalendar

D12, D09 = "data5512", "data5509"
WEATHER = ["temp_f", "dewpoint_f", "rel_humidity_pct", "wind_speed_mph", "cloud_cover_pct"]
HOLIDAYS = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2030-12-31")
QUANTILES = [round(0.025 + 0.05 * k, 3) for k in range(20)]
Q = np.array(QUANTILES, dtype="float32")
LOOKBACK, HORIZON = 168, 24
CARD = json.load(open(f"{D09}/model_card.json"))          # live card: same scaling numbers as production


def calendar_features(hours_utc):
    local = pd.DatetimeIndex(hours_utc).tz_convert("America/New_York")
    out = pd.DataFrame(index=pd.DatetimeIndex(hours_utc))
    out["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * local.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * local.dayofweek / 7)
    out["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    out["is_weekend"] = (local.dayofweek >= 5).astype(float)
    out["is_holiday"] = local.tz_localize(None).normalize().isin(HOLIDAYS).astype(float)
    return out


def scale_w(table):
    return np.column_stack([(table[c].values - CARD["weather_mean"][c]) / CARD["weather_std"][c] for c in WEATHER])


def load_data():
    df = pd.read_csv(f"{D12}/bdl_ct_load_hourly_2023_2026.csv", parse_dates=["hour_utc"]).set_index("hour_utc").sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    # live load after the class file (Nov 3 onward), the same 5-minute average the leaderboard scores
    live = pd.concat([pd.read_csv(f"{d}/ct_load_5min_hourly_master.csv", parse_dates=["hour_utc"]).set_index("hour_utc")["load_mw_5min_avg"]
                      for d in (D12, D09)])
    live = live[~live.index.duplicated()].sort_index()
    load = pd.concat([df["load_mw"], live[live.index > df.index.max()]])
    load = load.reindex(pd.date_range(load.index.min(), load.index.max(), freq="h"))
    hrrr = pd.read_csv(f"{D12}/bdl_hrrr_asissued_2023_2026.csv.gz", parse_dates=["init_utc", "hour_utc"])
    runs = {i: t.set_index("hour_utc")[WEATHER] for i, t in hrrr.groupby("init_utc")}
    return df, load, runs


def past_block(issue, load):
    ph = pd.date_range(issue - pd.Timedelta(hours=LOOKBACK), periods=LOOKBACK, freq="h")
    pl = (load.reindex(ph).values - CARD["load_mean"]) / CARD["load_std"]
    cal = calendar_features(ph)[["hour_sin", "hour_cos"]].values
    return np.column_stack([pl, cal]).astype("float32")


def future_block(issue, weather_table):
    fh = pd.date_range(issue + pd.Timedelta(hours=1), periods=HORIZON, freq="h")
    w = weather_table[WEATHER].reindex(fh)
    return np.column_stack([scale_w(w), calendar_features(fh).values]).astype("float32")


def usable_runs(issue, inits, n=3, ready_h=2):
    ok = inits[(inits <= issue - pd.Timedelta(hours=ready_h)) & (inits + pd.Timedelta(hours=48) >= issue + pd.Timedelta(hours=HORIZON))]
    return list(ok[-n:])


def weights_for(issues):
    t = (pd.DatetimeIndex(issues) + pd.Timedelta(hours=1)).tz_convert("America/New_York")
    m, d = t.month, t.day
    cold = (m == 11) | (m == 12) | ((m == 10) & (d >= 15)) | ((m == 1) & (d <= 15))
    shoulder = ((m == 1) & (d > 15)) | (m == 2) | (m == 3) | ((m == 10) & (d < 15))
    return np.where(cold, 3.0, np.where(shoulder, 1.5, 1.0)).astype("float32")


def pinball_loss(y_true, y_pred):
    e = keras.ops.expand_dims(y_true, -1) - y_pred
    return keras.ops.mean(keras.ops.maximum(Q * e, (Q - 1) * e))


def build(seed, tag="", compile=True, conv=32, units=64, dropout=0.0):
    keras.utils.set_random_seed(seed)
    p = keras.Input(shape=(LOOKBACK, 3), name="past")
    f = keras.Input(shape=(HORIZON, 13), name="future")
    x = layers.Conv1D(conv, 3, padding="same", activation="relu")(p)
    x = layers.MaxPooling1D(2)(x)
    s = layers.GRU(units, dropout=dropout)(x)
    m = layers.Concatenate()([layers.RepeatVector(HORIZON)(s), f])
    q = layers.GRU(units, return_sequences=True, dropout=dropout)(m)
    out = layers.TimeDistributed(layers.Dense(len(QUANTILES)))(q)
    net = keras.Model([p, f], out, name="net" + tag)
    if compile:
        net.compile(optimizer="adam", loss=pinball_loss)
    return net


def ensemble_of(nets):
    copies = []
    for k, n in enumerate(nets):
        c = build(0, tag="_member" + str(k + 1), compile=False)
        c.set_weights(n.get_weights())
        copies.append(c)
    p = keras.Input(shape=(LOOKBACK, 3), name="past")
    f = keras.Input(shape=(HORIZON, 13), name="future")
    outs = [c([p, f]) for c in copies]
    out = layers.Average(name="ensemble_average")(outs) if len(outs) > 1 else outs[0]
    return keras.Model([p, f], out, name="gru_ensemble")


def to_mw(x):
    return x * CARD["load_std"] + CARD["load_mean"]


def leh(piles):
    o = np.quantile(np.sort(piles, axis=-1), [0.1, 0.5, 0.9], axis=-1, method="hazen")
    return o[0], o[1], o[2]


def crps3(a, lo, m, hi):
    return (0.5 * np.abs(a - m) + 0.1 * (hi - lo) + np.maximum(lo - a, 0) + np.maximum(a - hi, 0)) / 1.5
