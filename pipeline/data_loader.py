import pandas as pd

def load_data(path: str, sample_frac: float = None) -> pd.DataFrame:
    """Carga dataset y opcionalmente toma una muestra para desarrollo rápido"""
    df = pd.read_csv(path)
    if sample_frac:
        df = df.sample(frac=sample_frac, random_state=42).reset_index(drop=True)
    return df

