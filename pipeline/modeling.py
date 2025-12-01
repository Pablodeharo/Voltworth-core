from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

def split_data(df, target='price_in_euro', test_size=0.2, random_state=42):
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def setup_preprocessor(numeric_features, categorical_features):
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])
    return preprocessor

def get_models(use_gpu_if_possible=False):
    import xgboost as xgb
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge

    xgb_params = {'tree_method': 'hist', 'predictor': 'cpu_predictor'}
    models = {
        'RandomForest': {
            'model': RandomForestRegressor(random_state=42, n_jobs=-1),
            'params': {
                'regressor__n_estimators': [100, 200],
                'regressor__max_depth': [10, 20, None],
                'regressor__min_samples_split': [2, 5]
            }
        },
        'XGBoost': {
            'model': xgb.XGBRegressor(random_state=42, n_jobs=-1, **xgb_params),
            'params': {
                'regressor__n_estimators': [100, 200],
                'regressor__max_depth': [6, 10],
                'regressor__learning_rate': [0.1, 0.01]
            }
        },
        'Ridge': {
            'model': Ridge(random_state=42),
            'params': {
                'regressor__alpha': [0.1, 1.0, 10.0]
            }
        }
    }
    return models
