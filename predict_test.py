# pipeline/predict_test.py
import pandas as pd
import joblib
from pipeline.feature_engineering import create_features

MODEL_PATH = "models/voltworth_price_predictor_cpu.pkl"

# Cargar modelo entrenado
pipeline = joblib.load(MODEL_PATH)
print("✅ Modelo cargado")

# Datos de ejemplo para predecir
data = {
    "brand": ["TESLA"],
    "model": ["Model 3"],
    "country": ["Germany"],
    "battery_capacity_kWh": [75.0],
    "electric_range_km": [480.0],
    "torque_nm": [450.0],
    "top_speed_kmh": [225.0],
    "seats": [5],
    "drivetrain": ["AWD"],
    "car_body_type": ["Sedan"],
    "age_years": [2],
    "km": [20000]
}

df_new = pd.DataFrame(data)

# Crear features adicionales (igual que en training)
df_new = create_features(df_new)

# Solo seleccionar features usadas por el modelo
metadata = joblib.load("models/voltworth_metadata.pkl")
numeric_features = metadata['features']['numeric']
categorical_features = metadata['features']['categorical']
available_features = [f for f in numeric_features + categorical_features if f in df_new.columns]

X_new = df_new[available_features]

# Predecir
preds = pipeline.predict(X_new)
df_new['predicted_price_euro'] = preds

print("\nPredicción de precio:")
print(df_new[['brand','model','country','km','predicted_price_euro']])
