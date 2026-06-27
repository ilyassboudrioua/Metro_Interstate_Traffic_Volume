import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
from algorithms import svrg, sgd, adam, mse_loss

# ============================================================
# ÉTAPE 6 — Graphiques finaux pour le rapport
# ============================================================

os.makedirs('results', exist_ok=True)

X_train = np.load('data/X_train.npy')
X_test  = np.load('data/X_test.npy')
y_train = np.load('data/y_train.npy')
y_test  = np.load('data/y_test.npy')

EPOCHS = 30

print("Entraînement des 3 algorithmes (patience ~3 min)...")
theta_svrg, hist_svrg = svrg(X_train, y_train, eta=0.005, epochs=EPOCHS)
theta_sgd,  hist_sgd  = sgd( X_train, y_train, eta=0.001, epochs=EPOCHS)
theta_adam, hist_adam = adam(X_train, y_train, eta=0.001, epochs=EPOCHS)

mse_svrg = mse_loss(X_test, y_test, theta_svrg)
mse_sgd  = mse_loss(X_test, y_test, theta_sgd)
mse_adam = mse_loss(X_test, y_test, theta_adam)

print(f"\nSVRG MSE test : {mse_svrg:.6f}")
print(f"SGD  MSE test : {mse_sgd:.6f}")
print(f"Adam MSE test : {mse_adam:.6f}")

epochs_range = range(1, EPOCHS + 1)

# ============================================================
# GRAPHIQUE 1 — Courbe de convergence principale
# ============================================================
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, hist_svrg, label='SVRG (proposition)', color='#185FA5', linewidth=2.5)
plt.plot(epochs_range, hist_sgd,  label='SGD (cours)',        color='#E85D24', linewidth=2,   linestyle='--')
plt.plot(epochs_range, hist_adam, label='Adam (cours)',       color='#1D9E75', linewidth=2,   linestyle='-.')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('MSE (train)', fontsize=12)
plt.title('Convergence des algorithmes — Prédiction du trafic urbain', fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/G1_convergence.png', dpi=150)
plt.close()
print("Graphique 1 sauvegardé : G1_convergence.png")

# ============================================================
# GRAPHIQUE 2 — Tableau comparatif visuel (barres)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4))
algos  = ['SVRG\n(notre algo)', 'SGD\n(cours)', 'Adam\n(cours)']
scores = [mse_svrg, mse_sgd, mse_adam]
colors = ['#185FA5', '#E85D24', '#1D9E75']
bars = ax.bar(algos, scores, color=colors, width=0.5, edgecolor='white', linewidth=1.2)
for bar, val in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002,
            f'{val:.5f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_ylabel('MSE sur le jeu de test', fontsize=12)
ax.set_title('Comparaison finale — MSE test', fontsize=13)
ax.set_ylim(min(scores) * 0.995, max(scores) * 1.008)
ax.grid(axis='y', alpha=0.3)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('results/G2_comparaison_mse.png', dpi=150)
plt.close()
print("Graphique 2 sauvegardé : G2_comparaison_mse.png")

# ============================================================
# GRAPHIQUE 3 — Prédiction vs Réalité (SVRG)
# ============================================================
y_pred = X_test @ theta_svrg
plt.figure(figsize=(8, 5))
plt.scatter(y_test[:500], y_pred[:500], alpha=0.4, color='#185FA5', s=15, label='Prédictions SVRG')
plt.plot([0, 1], [0, 1], 'r--', linewidth=1.5, label='Prédiction parfaite')
plt.xlabel('Volume réel (normalisé)', fontsize=12)
plt.ylabel('Volume prédit (normalisé)', fontsize=12)
plt.title('Prédiction vs Réalité — SVRG sur 500 exemples test', fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/G3_prediction_vs_reel.png', dpi=150)
plt.close()
print("Graphique 3 sauvegardé : G3_prediction_vs_reel.png")

# ============================================================
# GRAPHIQUE 4 — Sensibilité au learning rate de SVRG
# ============================================================
etas   = [0.001, 0.005, 0.01, 0.05]
colors_eta = ['#042C53', '#185FA5', '#85B7EB', '#B5D4F4']
plt.figure(figsize=(10, 5))
for eta, col in zip(etas, colors_eta):
    _, hist = svrg(X_train, y_train, eta=eta, epochs=20)
    plt.plot(range(1, 21), hist, label=f'η = {eta}', color=col, linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('MSE (train)', fontsize=12)
plt.title('Sensibilité de SVRG au learning rate η', fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/G4_sensibilite_eta.png', dpi=150)
plt.close()
print("Graphique 4 sauvegardé : G4_sensibilite_eta.png")

print("\n" + "="*50)
print("TOUS LES GRAPHIQUES SONT PRÊTS dans results/")
print("="*50)
print("G1_convergence.png       → courbe principale")
print("G2_comparaison_mse.png   → tableau visuel")
print("G3_prediction_vs_reel.png→ qualité des prédictions")
print("G4_sensibilite_eta.png   → analyse hyperparamètre")
print("\nProchaine étape : rédiger le rapport !")