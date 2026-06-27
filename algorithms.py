import numpy as np

# ============================================================
# ÉTAPE 4 — Implémentation des algorithmes d'optimisation
# ============================================================

# --- Fonctions de coût ---

def mse_loss(X, y, theta):
    residus = X @ theta - y
    return np.mean(residus ** 2)

def gradient_complet(X, y, theta, lam=0.01):
    n = len(y)
    grad = (2 / n) * X.T @ (X @ theta - y) + 2 * lam * theta
    return grad

def gradient_i(xi, yi, theta, lam=0.01):
    residu = xi @ theta - yi
    return 2 * residu * xi + 2 * lam * theta

# ============================================================
# 1. SVRG — Stochastic Variance Reduced Gradient
# ============================================================

def svrg(X, y, eta=0.01, m=None, epochs=20, lam=0.01):
    """
    SVRG — Johnson & Zhang (NIPS 2013)
    eta   : learning rate
    m     : taille inner loop (défaut = n)
    epochs: nombre d'outer loops
    lam   : régularisation Ridge
    """
    n, p = X.shape
    if m is None:
        m = n

    theta = np.zeros(p)
    history = []

    for epoch in range(epochs):
        # --- Outer loop : snapshot du gradient complet ---
        theta_snap = theta.copy()
        mu = gradient_complet(X, y, theta_snap, lam)

        # --- Inner loop : m étapes stochastiques ---
        for _ in range(m):
            i = np.random.randint(n)
            xi, yi = X[i], y[i]

            # Gradient réduit (variance réduite)
            g = gradient_i(xi, yi, theta, lam) \
              - gradient_i(xi, yi, theta_snap, lam) \
              + mu

            theta -= eta * g

        loss = mse_loss(X, y, theta)
        history.append(loss)

        if (epoch + 1) % 5 == 0:
            print(f"  SVRG  epoch {epoch+1:3d}/{epochs} — MSE: {loss:.6f}")

    return theta, history

# ============================================================
# 2. SGD — Descente de Gradient Stochastique (baseline)
# ============================================================

def sgd(X, y, eta=0.01, epochs=20, lam=0.01):
    """
    SGD classique — algorithme du cours
    """
    n, p = X.shape
    theta = np.zeros(p)
    history = []

    for epoch in range(epochs):
        indices = np.random.permutation(n)
        for i in indices:
            xi, yi = X[i], y[i]
            g = gradient_i(xi, yi, theta, lam)
            theta -= eta * g

        loss = mse_loss(X, y, theta)
        history.append(loss)

        if (epoch + 1) % 5 == 0:
            print(f"  SGD   epoch {epoch+1:3d}/{epochs} — MSE: {loss:.6f}")

    return theta, history

# ============================================================
# 3. ADAM — Adaptive Moment Estimation (référence moderne)
# ============================================================

def adam(X, y, eta=0.001, epochs=20, lam=0.01,
         beta1=0.9, beta2=0.999, epsilon=1e-8):
    """
    Adam — Kingma & Ba (ICLR 2015)
    algorithme du cours (méthode adaptative)
    """
    n, p = X.shape
    theta = np.zeros(p)
    m_t   = np.zeros(p)   # 1er moment
    v_t   = np.zeros(p)   # 2ème moment
    t     = 0
    history = []

    for epoch in range(epochs):
        indices = np.random.permutation(n)
        for i in indices:
            t += 1
            xi, yi = X[i], y[i]
            g = gradient_i(xi, yi, theta, lam)

            m_t = beta1 * m_t + (1 - beta1) * g
            v_t = beta2 * v_t + (1 - beta2) * g ** 2

            # Bias correction
            m_hat = m_t / (1 - beta1 ** t)
            v_hat = v_t / (1 - beta2 ** t)

            theta -= eta * m_hat / (np.sqrt(v_hat) + epsilon)

        loss = mse_loss(X, y, theta)
        history.append(loss)

        if (epoch + 1) % 5 == 0:
            print(f"  Adam  epoch {epoch+1:3d}/{epochs} — MSE: {loss:.6f}")

    return theta, history