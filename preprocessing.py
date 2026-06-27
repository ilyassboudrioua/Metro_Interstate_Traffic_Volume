import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import os

# ============================================================
# ÉTAPE 3 — Pré-traitement des données
# ============================================================

CSV_PATH = r'C:\Users\boudrioua ilyass\Desktop\S2\OPTIMISATION AVANCEE POUR MACHINE LEARNING\projet\Metro_Interstate_Traffic_Volume.csv'

df = pd.read_csv(CSV_PATH)

# --- 1. Extraction des features temporelles ---
df['date_time'] = pd.to_datetime(df['date_time'])
df['heure']     = df['date_time'].dt.hour
df['jour']      = df['date_time'].dt.dayofweek
df['mois']      = df['date_time'].dt.month

# --- 2. Nettoyage ---
# Remplacer holiday NaN par 'None'
df['holiday'] = df['holiday'].fillna('None')
# Supprimer température aberrante (0 Kelvin impossible)
df = df[df['temp'] > 100]
# Supprimer pluie extrême (outlier)
df = df[df['rain_1h'] < 1000]

print(f"Taille apres nettoyage : {df.shape}")

# --- 3. Encodage one-hot des variables catégorielles ---
df = pd.get_dummies(df, columns=['weather_main'], drop_first=False)
df['is_holiday'] = (df['holiday'] != 'None').astype(int)

# --- 4. Sélection des features finales ---
feature_cols = ['heure', 'jour', 'mois', 'temp', 'rain_1h',
                'snow_1h', 'clouds_all', 'is_holiday'] + \
               [c for c in df.columns if c.startswith('weather_main_')]

X = df[feature_cols].values.astype(float)
y = df['traffic_volume'].values.astype(float)

print(f"Features utilisees ({X.shape[1]}) : {feature_cols}")

# --- 5. Normalisation MinMax ---
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X = scaler_X.fit_transform(X)
y = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# --- 6. Split train / test (80 / 20) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train : {X_train.shape}  |  Test : {X_test.shape}")

# --- 7. Sauvegarde ---
os.makedirs('data', exist_ok=True)
np.save('data/X_train.npy', X_train)
np.save('data/X_test.npy',  X_test)
np.save('data/y_train.npy', y_train)
np.save('data/y_test.npy',  y_test)

print("\nPre-traitement termine ! Fichiers sauvegardes dans data/")
print("Prochaine etape : implementer SVRG !")