import numpy as np
import matplotlib.pyplot as plt
import os
from algorithms import svrg, sgd, adam, mse_loss

# ============================================================
# ÉTAPE 5 — Comparaison SVRG vs SGD vs Adam
# ============================================================

os.makedirs('results', exist_ok=True)

# --- Charger les données pré-traitées ---
X_train = np.load('data/X_train.npy')
X_test  = np.load('data/X_test.npy')
y_train = np.load('data/y_train.npy')
y_test  = np.load('data/y_test.npy')

print(f"Donnees chargees : X_train {X_train.shape}")
print("=" * 50)

EPOCHS = 20

# --- Entraînement ---
print("\n[1/3] Entrainement SVRG...")
theta_svrg, hist_svrg = svrg(X_train, y_train, eta=0.01, epochs=EPOCHS)

print("\n[2/3] Entrainement SGD...")
theta_sgd, hist_sgd   = sgd(X_train, y_train,  eta=0.001, epochs=EPOCHS)

print("\n[3/3] Entrainement Adam...")
theta_adam, hist_adam = adam(X_train, y_train, eta=0.001, epochs=EPOCHS)

# --- Évaluation sur le test ---
mse_svrg = mse_loss(X_test, y_test, theta_svrg)
mse_sgd  = mse_loss(X_test, y_test, theta_sgd)
mse_adam = mse_loss(X_test, y_test, theta_adam)

print("\n" + "=" * 50)
print("RESULTATS FINAUX SUR LE JEU DE TEST")
print("=" * 50)
print(f"  SVRG  MSE test : {mse_svrg:.6f}")
print(f"  SGD   MSE test : {mse_sgd:.6f}")
print(f"  Adam  MSE test : {mse_adam:.6f}")
print("=" * 50)

# --- Graphique de convergence ---
plt.figure(figsize=(10, 5))
plt.plot(hist_svrg, label='SVRG (notre algo)', color='steelblue', linewidth=2)
plt.plot(hist_sgd,  label='SGD (cours)',       color='coral',     linewidth=2, linestyle='--')
plt.plot(hist_adam, label='Adam (cours)',       color='green',     linewidth=2, linestyle='-.')
plt.xlabel('Epoch')
plt.ylabel('MSE (train)')
plt.title('Convergence : SVRG vs SGD vs Adam\nPrédiction du trafic urbain')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/comparaison_convergence.png', dpi=150)
plt.show()
print("\nGraphique sauvegardé dans results/comparaison_convergence.png")