"""
TP temps réel 6 — UKF et filtre particulaire : le pendule (ouverture, code fourni)
E5e Filtrage adaptatif (ESEO)

Même pendule et même capteur qu'au TP5 : une mesure d'angle d(n), en degrés,
toutes les dt = 20 ms. À chaque mesure, le simulateur appelle update(d), qui
met à jour self.w (état estimé [theta (rad), omega (rad/s)]) et self.P.
Pour le filtre particulaire, le simulateur affiche aussi le nuage
self.particules (N_p x 2) et le nombre effectif de particules self.neff.

Le code est complet et fonctionne : on ne le complète pas, on joue sur les
réglages (dictionnaire REGLAGES en bas du fichier) et l'on observe. Lire les
méthodes update() pour relier chaque ligne au cours.

L'EKF du TP5 est fourni (classe EKF), pour comparer : dans REGLAGES, ajouter
classe='EKF' à une étape pour la rejouer avec l'EKF (les réglages propres
aux autres filtres, comme Np ou melange, sont alors ignorés).

Lancer ce fichier : une fenêtre s'ouvre, le pendule vrai et estimé s'animent
en temps réel. À vous de juger, sur les courbes, si le filtre fonctionne.
moteur_etat.py et moteur_tr.py doivent être dans le même dossier (ne pas les
modifier).

Progression (changer ETAPE en bas du fichier) :
  1. Kalman « unscented » (UKF) : points sigma, sans jacobienne.
  2. Filtre particulaire (bootstrap, rééchantillonnage systématique).
  3. Capteur précis (5°) mais 5 % de mesures aberrantes (80°) : vraisemblance
     gaussienne, puis en mélange (melange=True).
"""
import numpy as np

# ------------------------------------------------------------------ le modèle (connu)
DT = 0.02
G, LONGUEUR, FROTTEMENT, MASSE = 9.81, 0.4, 0.01, 1.0
RAD = 180 / np.pi


def f(W):
    """modèle d'état non linéaire (Euler), pour un état [theta, omega] ou un tableau d'états (N x 2)"""
    W = np.asarray(W, dtype=float)
    th, om = W[..., 0], W[..., 1]
    return np.stack([th + DT * om,
                     om - (G / LONGUEUR) * np.sin(th) * DT - FROTTEMENT / (MASSE * LONGUEUR ** 2) * om * DT], axis=-1)


def g(W):
    """mesure : l'angle en degrés"""
    return RAD * np.asarray(W, dtype=float)[..., 0]


class EKF:
    """Kalman étendu du TP5 (fourni, complet)."""

    def __init__(self, w0, Q, Rv, **autres):          # autres : réglages des autres filtres, ignorés
        self.w = np.array(w0, dtype=float); self.P = 0.01 * np.eye(2)
        self.Q = np.diag(Q); self.Rv = Rv; self.k = np.zeros(2)
        self.C = np.array([RAD, 0])

    def update(self, d):
        th, om = self.w
        A = np.array([[1, DT], [-(G / LONGUEUR) * np.cos(th) * DT, 1 - FROTTEMENT * DT / (MASSE * LONGUEUR ** 2)]])
        w_pred = f(self.w); P_pred = A @ self.P @ A.T + self.Q
        S = self.Rv + self.C @ P_pred @ self.C
        self.k = P_pred @ self.C / S
        self.w = w_pred + self.k * (d - self.C @ w_pred)
        self.P = P_pred - np.outer(self.k, self.C @ P_pred)


class UKF:
    """Étape 1 — Kalman unscented : 2M + 1 points sigma passés dans f, puis dans g."""

    def __init__(self, w0, Q, Rv, alpha=1.0, beta=2.0, kappa=0.0):
        self.w = np.array(w0, dtype=float); self.P = 0.01 * np.eye(2)
        self.Q = np.diag(Q); self.Rv = Rv; self.k = np.zeros(2)
        M = 2
        self.c = alpha ** 2 * (M + kappa)
        self.Wm = np.full(2 * M + 1, 1 / (2 * self.c))       # poids des moyennes
        self.Wc = self.Wm.copy()                              # poids des covariances
        self.Wm[0] = 1 - M / self.c
        self.Wc[0] = self.Wm[0] + 1 - alpha ** 2 + beta

    def points_sigma(self, w, P):
        """renvoie les 2M + 1 points sigma (tableau (2M+1) x M) : w, w + sqrt(c) L_i, w - sqrt(c) L_i, P = L Lᵀ"""
        L = np.linalg.cholesky(P)
        D = np.sqrt(self.c) * L.T                             # lignes : sqrt(c) fois les colonnes de L
        return np.vstack([w, w + D, w - D])

    def update(self, d):
        # 1. prédire : points sigma autour de (w, P), passés dans f ; moyenne et covariance pondérées, + Q
        # 2. nouveaux points sigma autour de la prédiction, passés dans g :
        #    mesure prédite d_hat, variance S (+ Rv), covariance croisée P_wd
        # 3. corriger : k = P_wd / S ; w = w_pred + k (d - d_hat) ; P = P_pred - k S kᵀ
        X = self.points_sigma(self.w, self.P)
        Y = f(X)                                              # 1. prédire
        w_pred = self.Wm @ Y
        dY = Y - w_pred
        P_pred = (self.Wc * dY.T) @ dY + self.Q
        X2 = self.points_sigma(w_pred, P_pred)                # 2. mesure prédite
        Z = g(X2)
        d_hat = self.Wm @ Z
        dZ = Z - d_hat
        S = self.Wc @ dZ ** 2 + self.Rv
        P_wd = (self.Wc * (X2 - w_pred).T) @ dZ
        self.k = P_wd / S                                     # 3. corriger
        self.w = w_pred + self.k * (d - d_hat)
        self.P = P_pred - S * np.outer(self.k, self.k)


class FiltreParticulaire:
    """Étapes 2 et 3 — filtre particulaire « bootstrap »."""

    def __init__(self, w0, Np, Q, Rv, melange=False, seuil=0.5, graine=0):
        self.rng = np.random.default_rng(graine)
        self.Np = Np
        self.sq = np.sqrt(np.array(Q, dtype=float))           # écarts-types du bruit d'état
        self.Rv = Rv
        self.melange = melange                                # étape 3 : vraisemblance en mélange
        self.seuil = seuil                                    # rééchantillonner si N_eff < seuil * Np
        self.particules = np.array(w0, dtype=float) + 0.1 * self.rng.standard_normal((Np, 2))
        self.poids = np.full(Np, 1 / Np)
        self.w = np.array(w0, dtype=float); self.P = 0.01 * np.eye(2)
        self.neff = Np

    def log_vraisemblance(self, e):
        """log p(d | particule) à une constante près, e = d - g(particule) en degrés"""
        if not self.melange:
            return -0.5 * e ** 2 / self.Rv
        eps, s1, s2 = 0.05, 5.0, 80.0                         # 95 % : capteur à 5° ; 5 % : aberrations à 80°
        l1 = np.log(1 - eps) - np.log(s1) - 0.5 * e ** 2 / s1 ** 2
        l2 = np.log(eps) - np.log(s2) - 0.5 * e ** 2 / s2 ** 2
        return np.logaddexp(l1, l2)

    def reechantillonner(self):
        """rééchantillonnage systématique : un seul tirage u, positions (i + u) / Np dans la somme cumulée des poids"""
        pos = (np.arange(self.Np) + self.rng.random()) / self.Np
        cum = np.cumsum(self.poids); cum[-1] = 1.0
        idx = np.searchsorted(cum, pos)
        self.particules = self.particules[idx]
        self.poids = np.full(self.Np, 1 / self.Np)

    def update(self, d):
        # 1. prédire : chaque particule passe dans f, plus un tirage du bruit d'état
        # 2. peser : poids multipliés par la vraisemblance (log-vraisemblances, moins leur maximum), normalisés
        # 3. estimer : w = moyenne pondérée des particules ; P = covariance pondérée
        # 4. N_eff = 1 / somme des poids² ; rééchantillonner si N_eff < seuil * Np
        X = f(self.particules) + self.sq * self.rng.standard_normal((self.Np, 2))
        self.particules = X
        ll = self.log_vraisemblance(d - g(X))
        r = self.poids * np.exp(ll - ll.max())
        self.poids = r / r.sum()
        self.w = self.poids @ X
        dX = X - self.w
        self.P = (self.poids * dX.T) @ dX
        self.neff = 1 / np.sum(self.poids ** 2)
        if self.neff < self.seuil * self.Np:
            self.reechantillonner()


# ---------------------------------------------------------------------- réglages
ETAPE = 1

REGLAGES = {        # Q : diagonale du bruit d'état ; Rv : bruit du capteur (deg²) ; Np : nombre de particules
                    # UKF : alpha, beta, kappa (par défaut 1, 2, 0)
                    # filtre particulaire : seuil (rééchantillonner si N_eff < seuil * Np ; 0,5 par défaut,
                    #   0 : jamais), melange (vraisemblance en mélange), graine (tirages aléatoires)
                    # classe='EKF' : rejouer l'étape avec l'EKF du TP5
    1: dict(Q=[1e-3, 1e-2], Rv=42.1 ** 2),
    2: dict(Np=1000, Q=[1e-3, 1e-2], Rv=42.1 ** 2),
    3: dict(Np=1000, Q=[1e-3, 1e-2], Rv=5.0 ** 2, melange=False),
}

if __name__ == '__main__':
    import moteur_etat
    moteur_etat.lancer(6, ETAPE, globals(), vitesse=1)
