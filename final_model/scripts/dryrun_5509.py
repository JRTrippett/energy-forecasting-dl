# Run forecast-24h-dl (your fork's code) locally against the real 5509 bucket in dry-run mode (writes nothing),
# with a LOCAL model file and optional card overrides.  usage: dryrun_5509.py model.keras '{"range_widen": 1.3}'
import json, os, shutil, sys
os.environ["PROJECT_ID"] = os.environ["GCS_BUCKET"] = "energy-jt-5509-f26-515117"
sys.path.insert(0, "fork5509/cloud_function/forecast-24h-dl")
import main
from google.cloud import storage

LOCAL_MODEL = os.path.abspath(sys.argv[1])
OVERRIDE = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
real_client = storage.Client


class ModelBlob:
    def exists(self):
        return True
    def download_to_filename(self, path):
        shutil.copy(LOCAL_MODEL, path)


class CardBlob:
    def __init__(self, b):
        self.b = b
    def exists(self):
        return True
    def download_as_text(self):
        c = json.loads(self.b.download_as_text())
        c.update(OVERRIDE)
        return json.dumps(c)


class Bucket:
    def __init__(self, b):
        self.b = b
    def blob(self, key):
        if key == main.MODEL_KEY:
            return ModelBlob()
        if key == main.CARD_KEY:
            return CardBlob(self.b.blob(key))
        return self.b.blob(key)


class Client:
    def __init__(self, project=None):
        self.c = real_client(project=project)
    def bucket(self, name):
        return Bucket(self.c.bucket(name))


main.storage.Client = Client
print(json.dumps(main.run_once(dry_run=True), indent=1, default=str))
