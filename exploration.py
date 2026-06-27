import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.makedirs('results', exist_ok=True)
# ============================================================
# ÉTAPE 2 — Exploration du dataset (EDA)
# ============================================================

df = pd.read_csv(r'C:\Users\boudrioua ilyass\Desktop\S2\OPTIMISATION AVANCEE POUR MACHINE LEARNING\projet\Metro_Interstate_Traffic_Volume.csv')
# --- Aperçu général ---
print("Taille du dataset :", df.shape)
print("\nColonnes :\n", df.dtypes)
print("\nStatistiques :\n", df.describe())

# --- Pré-traitement date ---
df['date_time'] = pd.to_datetime(df['date_time'])
df['heure']     = df['date_time'].dt.hour
df['jour']      = df['date_time'].dt.dayofweek   # 0=Lundi, 6=Dimanche
df['mois']      = df['date_time'].dt.month

# --- Graphique 1 : Trafic moyen par heure ---
plt.figure(figsize=(10, 4))
df.groupby('heure')['traffic_volume'].mean().plot(kind='bar', color='steelblue')
plt.title('Volume de trafic moyen par heure de la journée')
plt.xlabel('Heure')
plt.ylabel('Volume moyen')
plt.tight_layout()
plt.savefig('results/trafic_par_heure.png')
plt.show()
print("Graphique 1 sauvegardé.")

# --- Graphique 2 : Trafic moyen par jour de la semaine ---
jours = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']
plt.figure(figsize=(8, 4))
df.groupby('jour')['traffic_volume'].mean().plot(kind='bar', color='coral')
plt.xticks(range(7), jours, rotation=30)
plt.title('Volume de trafic moyen par jour de la semaine')
plt.ylabel('Volume moyen')
plt.tight_layout()
plt.savefig('results/trafic_par_jour.png')
plt.show()
print("Graphique 2 sauvegardé.")

# --- Graphique 3 : Distribution du volume de trafic ---
plt.figure(figsize=(8, 4))
sns.histplot(df['traffic_volume'], bins=50, color='steelblue')
plt.title('Distribution du volume de trafic')
plt.xlabel('Volume de trafic')
plt.tight_layout()
plt.savefig('results/distribution_trafic.png')
plt.show()
print("Graphique 3 sauvegardé.")

# --- Graphique 4 : Corrélation température / trafic ---
plt.figure(figsize=(6, 4))
plt.scatter(df['temp'], df['traffic_volume'], alpha=0.1, color='teal', s=2)
plt.title('Température vs Volume de trafic')
plt.xlabel('Température (K)')
plt.ylabel('Volume de trafic')
plt.tight_layout()
plt.savefig('results/temp_vs_trafic.png')
plt.show()
print("Graphique 4 sauvegardé.")

print("\nEDA terminée ! Regardez vos graphiques dans le dossier results/")