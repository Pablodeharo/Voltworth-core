import joblib
import json

def save_model_pipeline(pipeline, path):
    joblib.dump(pipeline, path)
    print(f"✅ Pipeline guardado: {path}")

def save_metadata(metadata, path):
    joblib.dump(metadata, path)
    print(f"✅ Metadata guardada: {path}")

def save_json(results, path):
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✅ Resultados guardados en JSON: {path}")
