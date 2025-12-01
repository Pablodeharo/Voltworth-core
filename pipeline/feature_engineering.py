import pandas as pd
import numpy as np

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # vehicle_age y mileage_in_km para compatibilidad
    df['vehicle_age'] = df['age_years']
    df['mileage_in_km'] = df['km']

    # km por año
    df['km_per_year'] = df['mileage_in_km'] / df['vehicle_age'].replace(0, 1)
    df['km_per_year'] = df['km_per_year'].clip(upper=50000)

    # power to battery ratio y interacción
    df['power_to_battery_ratio'] = df['torque_nm'] / df['battery_capacity_kWh'].replace(0, np.nan)
    df['power_to_battery_ratio'] = df['power_to_battery_ratio'].fillna(df['power_to_battery_ratio'].median())
    df['power_age_interaction'] = df['torque_nm'] * df['vehicle_age']

    # Categorías
    df['age_category'] = pd.cut(df['vehicle_age'], bins=[-1,2,5,10,100], labels=['Nuevo','Reciente','Usado','Antiguo'])
    df['mileage_category'] = pd.cut(df['mileage_in_km'], bins=[-1,30000,80000,150000,1_000_000], labels=['Bajo','Medio','Alto','MuyAlto'])
    df['brand_year'] = df['brand'].astype(str) + '_' + df['vehicle_age'].astype(str)

    # ratios adicionales
    df['km_per_torque'] = df['mileage_in_km'] / df['torque_nm'].replace(0, np.nan)
    df['km_per_speed'] = df['mileage_in_km'] / df['top_speed_kmh'].replace(0, np.nan)
    df['km_per_torque'] = df['km_per_torque'].fillna(df['km_per_torque'].median())
    df['km_per_speed'] = df['km_per_speed'].fillna(df['km_per_speed'].median())

    created = ['vehicle_age','km_per_year','age_category','mileage_category','brand_year',
               'power_to_battery_ratio','power_age_interaction','km_per_torque','km_per_speed']
    print(f"✅ Features creadas ({len(created)}): {', '.join(created)}")
    return df
