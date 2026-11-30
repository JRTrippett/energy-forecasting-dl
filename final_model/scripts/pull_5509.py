# Download the 5509 bucket's live model, card, run summary, datasets and forecast history (read-only).
import os, json
from google.cloud import storage

PROJECT = BUCKET = "energy-jt-5509-f26-515117"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data5509")
os.makedirs(OUT, exist_ok=True)
bucket = storage.Client(project=PROJECT).bucket(BUCKET)
keys = ["energy/models/model.keras", "energy/models/model_card.json", "energy/forecasts/run_summary.json",
        "energy/datasets/forecasts_master.csv", "energy/datasets/ct_load_5min_hourly_master.csv",
        "energy/datasets/bdl_weather_forecast_master.csv", "energy/datasets/bdl_weather_obs_master.csv",
        "energy/datasets/isone_ct_forecast_master.csv"]
for k in keys:
    b = bucket.blob(k)
    if b.exists():
        b.download_to_filename(os.path.join(OUT, os.path.basename(k)))
        b.reload()
        print("ok ", k, round(b.size / 1e6, 2), "MB", b.updated)
    else:
        print("missing", k)
print(json.dumps(json.load(open(os.path.join(OUT, "run_summary.json"))), indent=1)[:1500])
