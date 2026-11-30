# Final 5509 model: the same network trained on HRRR forecasts as issued (3 runs per issue hour), cold-season weights,
# 3 seeds, on ALL data through the end of the HRRR file (Oct 29, 2026), fixed epochs (no validation left to watch).
import sys
from dl5509 import *
exec(open("exp_hrrr_5509.py").read().split("train_end, valid_end")[0].split("from dl5509 import *")[1])

EPOCHS = {5509: 13, 11: 6, 23: 11}          # best epochs from early stopping (12, 5, 10) x 1.1
allpos = np.arange(LOOKBACK, len(H) - HORIZON)
trp, trf, try_, tri = build_set(allpos, "hrrr", (0, 1, 2))
w = weights_for(H[tri])
print("final training set", trp.shape[0], "samples, last issue", H[tri.max()], flush=True)
for seed in (5509, 11, 23):
    t = time.time()
    net = build(seed, tag=f"_final_{seed}")
    net.fit([trp, trf], try_, sample_weight=w, epochs=EPOCHS[seed], batch_size=128, verbose=0)
    net.save_weights(f"final_hrrr_{seed}.weights.h5")
    print("seed", seed, "done in", round((time.time() - t) / 60, 1), "min", flush=True)
nets = []
for seed in (5509, 11, 23):
    n = build(seed, tag=f"_final_{seed}", compile=False)
    n.load_weights(f"final_hrrr_{seed}.weights.h5")
    nets.append(n)
ens = ensemble_of(nets)
ens.save("final_hrrr_ensemble.keras")
re = keras.models.load_model("final_hrrr_ensemble.keras", compile=False)
x = [trp[:4], trf[:4]]
print("reload ok:", bool(np.allclose(re.predict(x, verbose=0), ens.predict(x, verbose=0), atol=1e-4)), "| output", re.output_shape)
