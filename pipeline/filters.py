import pandas as pd

def filter_ev_hybrid(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra solo vehículos eléctricos e híbridos"""
    df_filtered = df[df["fuel_type"].isin(["Electric", "Hybrid"])].copy()
    print(f"📊 Filtrado EV/Hybrid: {df_filtered.shape[0]} filas")
    print(df_filtered["fuel_type"].value_counts())
    return df_filtered
