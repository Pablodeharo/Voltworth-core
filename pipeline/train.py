# pipeline/train.py
import os
import traceback
import pandas as pd
from pipeline.data_loader import load_data
from pipeline.feature_engineering import create_features
from pipeline.modeling import split_data, setup_preprocessor, get_models
from pipeline.evaluation import evaluate_model, plot_feature_importance
from pipeline.save_artifacts import save_model_pipeline, save_metadata, save_json
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIG ====================
DATA_PATH = "/home/pablo/Documentos/Voltworth-v1.2/Data_final/ml_dataset.csv"
MODELS_DIR = "models"
SAMPLE_FRACTION = None   # None = usar todo el dataset
MAX_CATEGORIES = 20      # limitar categorías de columnas categóricas
RANDOM_STATE = 42
USE_XGB_GPU_IF_POSSIBLE = False  # CPU siempre

os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 60)
print("🚗 VOLTWORTH - TRAIN PIPELINE CPU FINAL")
print("=" * 60)

try:
    # 1️⃣ Cargar datos
    print("[1/5] Cargando datos...")
    df = load_data(DATA_PATH, sample_frac=SAMPLE_FRACTION)
    print(f"📊 Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")

    # 2️⃣ Crear features
    print("[2/5] Creando features...")
    df = create_features(df)

    # 3️⃣ Selección de features
    core_features = ['brand','model','country','battery_capacity_kWh','electric_range_km',
                     'torque_nm','top_speed_kmh','seats','drivetrain','car_body_type',
                     'age_years','km']

    engineered_features = ['vehicle_age','km_per_year','age_category','mileage_category','brand_year',
                           'power_to_battery_ratio','power_age_interaction','km_per_torque','km_per_speed']

    available_features = [f for f in core_features + engineered_features if f in df.columns]

    numeric_features = [f for f in available_features if pd.api.types.is_numeric_dtype(df[f])]
    categorical_features = [f for f in available_features if pd.api.types.is_object_dtype(df[f])]

    # Limitar categorías para no explotar memoria
    for col in categorical_features:
        top_categories = df[col].value_counts().nlargest(MAX_CATEGORIES).index
        df[col] = df[col].where(df[col].isin(top_categories), other='Other')

    target = 'price_in_euro'
    df_model = df[numeric_features + categorical_features + [target]].dropna().reset_index(drop=True)
    print(f"[3/5] Datos para modelado: {df_model.shape[0]} filas")

    # 4️⃣ Split train/test y preprocesador
    X_train, X_test, y_train, y_test = split_data(df_model, target=target, test_size=0.2, random_state=RANDOM_STATE)
    preprocessor = setup_preprocessor(numeric_features, categorical_features)
    print(f"✅ Preprocessor listo: {len(numeric_features)} num / {len(categorical_features)} cat")
    print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # 5️⃣ Entrenamiento
    models = get_models(use_gpu_if_possible=USE_XGB_GPU_IF_POSSIBLE)
    best_pipeline = None
    best_mae = float('inf')
    best_model_name = None
    all_results = {}

    for name, info in models.items():
        print(f"\n--- Entrenando {name} ---")
        pipeline = Pipeline([('preprocessor', preprocessor), ('regressor', info['model'])])

        if name in ['RandomForest', 'XGBoost']:
            grid = GridSearchCV(pipeline, info['params'], cv=3,
                                scoring='neg_mean_absolute_error', n_jobs=1, verbose=1)
            grid.fit(X_train, y_train)
            best_pipeline_iter = grid.best_estimator_
            print("   ✅ Mejores params:", grid.best_params_)
        else:
            pipeline.fit(X_train, y_train)
            best_pipeline_iter = pipeline

        metrics, y_pred = evaluate_model(best_pipeline_iter, X_test, y_test)
        print(f"   MAE: {metrics['mae']:.2f} | R2: {metrics['r2']:.4f}")

        all_results[name] = {'pipeline': best_pipeline_iter, 'metrics': metrics}

        if metrics['mae'] < best_mae:
            best_mae = metrics['mae']
            best_pipeline = best_pipeline_iter
            best_model_name = name

    # 6️⃣ Guardado de artefactos
    model_path = os.path.join(MODELS_DIR, 'voltworth_price_predictor_cpu.pkl')
    save_model_pipeline(best_pipeline, model_path)

    metadata_path = os.path.join(MODELS_DIR, 'voltworth_metadata.pkl')
    metadata = {
        'best_model': best_model_name,
        'metrics': all_results[best_model_name]['metrics'],
        'features': {'numeric': numeric_features, 'categorical': categorical_features},
        'training_info': {'train_size': len(X_train), 'test_size': len(X_test), 'sample_fraction': SAMPLE_FRACTION}
    }
    save_metadata(metadata, metadata_path)

    json_path = os.path.join(MODELS_DIR, 'training_results.json')
    results_json = {m: {'metrics': v['metrics'], 'is_best': (m == best_model_name)} for m, v in all_results.items()}
    save_json(results_json, json_path)

    # Feature importance
    plot_feature_importance(best_pipeline, numeric_features, categorical_features, save_path=f"{MODELS_DIR}/feature_importance.png")
    plt.close('all')  # cerrar plots

    print("\n✅ ENTRENAMIENTO COMPLETADO (CPU)")
    print(f"🏆 Mejor modelo: {best_model_name} | MAE: {best_mae:.2f} €")
    print(f"📁 Artefactos en: {MODELS_DIR}/")

except Exception as e:
    print("❌ Error en pipeline:")
    traceback.print_exc()
    raise
