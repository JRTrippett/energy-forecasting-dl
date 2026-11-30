# Ship the HRRR-trained ensemble to the 5509 bucket (old model kept in history/), run forecast-24h-dl once, check.
import io, json, subprocess, time
from datetime import datetime, timezone
import pandas as pd
from google.cloud import storage

PROJECT = BUCKET = "energy-jt-5509-f26-515117"
b = storage.Client(project=PROJECT).bucket(BUCKET)
card = json.loads(b.blob("energy/models/model_card.json").download_as_text())
now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
card.update({
    "trained_at": now,
    "range_widen": 1.2,
    "tuned_network": "GRU_conv32_layers1_units64_drop0.0 x3 seed ensemble, trained on HRRR forecasts as issued",
    "weather_in_training": "HRRR as issued: the 3 newest runs usable at each issue hour (2023-01 to 2026-10-15), not observed weather",
    "validation": "early stopping on Oct 15 2025 - Jan 15 2026 (newest HRRR run); cold-season weights 3x / shoulder 1.5x; final refit on all data, epochs = best x 1.1",
    "real_test_cold_2025_hrrr_pooled": {"range_widen": 1.2, "CRPS skill": 0.761, "CRPS (MW)": 53.6, "inside (%)": 82.5,
                                        "width (MW)": 278, "previous_obs_trained_ensemble_CRPS": 60.9},
    "recent_check_nov_2026_nws": {"new_CRPS": 55.5, "previous_CRPS": 58.9},
    "trained_on_machine": "local Mac (Keras 3.15.1, same as forecast-24h-dl)",
})
card.pop("test_mae_mw", None)
stamp = now.replace(":", "-")
with open("model_card_5509_hrrr.json", "w") as f:
    json.dump(card, f, indent=1)
b.blob(f"energy/models/history/model_{stamp}.keras").upload_from_filename("final_hrrr_ensemble.keras")
b.blob(f"energy/models/history/model_card_{stamp}.json").upload_from_filename("model_card_5509_hrrr.json")
b.blob("energy/models/model.keras").upload_from_filename("final_hrrr_ensemble.keras")
b.blob("energy/models/model_card.json").upload_from_filename("model_card_5509_hrrr.json")
print("uploaded model + card", now)

started = datetime.now(timezone.utc)
subprocess.run(["/opt/homebrew/bin/gcloud", "scheduler", "jobs", "run", "forecast-24h-dl-hourly", "--location=us-central1",
                f"--project={PROJECT}"], check=True)
latest = b.blob("energy/forecasts/latest.csv")
for _ in range(24):
    time.sleep(15)
    latest.reload()
    if latest.updated > started:
        df = pd.read_csv(io.BytesIO(latest.download_as_bytes()))
        rs = json.loads(b.blob("energy/forecasts/run_summary.json").download_as_text())
        print("LIVE:", df["range_method"].iloc[0], "| model_version", rs.get("model_version"), "| avg width",
              round(float((df.predicted_high_mw - df.predicted_low_mw).mean())), "MW")
        print(df[["target_hour_utc", "predicted_low_mw", "predicted_load_mw", "predicted_high_mw"]].head(4).to_string())
        break
else:
    print("no new forecast within 6 minutes; it still runs at :20")
