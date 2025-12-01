from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred)
    }
    return metrics, y_pred

def plot_feature_importance(model, numeric_features, categorical_features, save_path=None):
    try:
        importances = None
        if hasattr(model.named_steps['regressor'], 'feature_importances_'):
            importances = model.named_steps['regressor'].feature_importances_
        elif hasattr(model.named_steps['regressor'], 'coef_'):
            importances = model.named_steps['regressor'].coef_
        else:
            print("⚠️ No se pudo extraer feature importance")
            return

        feature_names = numeric_features + list(model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features))
        df_imp = pd.DataFrame({'feature': feature_names, 'importance': importances})
        df_imp.sort_values('importance', ascending=False, inplace=True)

        plt.figure(figsize=(12,6))
        plt.barh(df_imp['feature'], df_imp['importance'])
        plt.gca().invert_yaxis()
        plt.title("Feature Importance")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        plt.show()
    except Exception as e:
        print(f"⚠️ Error plotting feature importance: {e}")
