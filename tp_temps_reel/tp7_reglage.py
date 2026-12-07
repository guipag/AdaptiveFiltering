"""
TP temps réel 7 — Lisser, estimer un paramètre, régler le filtre en ligne (ouverture, code fourni)
E5e Filtrage adaptatif (ESEO)

Même pendule et même capteur qu'aux TP5 et TP6 : une mesure d'angle d(n), en
degrés, toutes les dt = 20 ms ; à chaque mesure, le simulateur appelle
update(d), qui met à jour self.w et self.P. Le modèle d'état et sa jacobienne
sont fournis (fonctions f et jacobienne, schéma d'Euler semi-implicite, stable).

Le code est complet et fonctionne : on ne le complète pas, on joue sur les
réglages (dictionnaire REGLAGES en bas du fichier) et l'on observe. Lire les
méthodes update() pour relier chaque ligne au cours.

Attributs supplémentaires lus par le simulateur :
  étape 1 : self.w_lisse (estimation lissée de l'instant n - L) et self.retard (L)
  étape 2 : l'état a trois composantes, self.w = [theta, omega, l]
  étape 3 : self.Rv (bruit de mesure utilisé par le filtre)

Lancer ce fichier : une fenêtre s'ouvre, l'animation montre le pendule vrai et
estimé et les courbes utiles. À vous de juger si le filtre fonctionne.
moteur_etat.py et moteur_tr.py doivent être dans le même dossier.

Progression (changer ETAPE en bas du fichier) :
  1. Lissage à retard fixe : accepter L échantillons de retard pour mieux estimer.
  2. État augmenté : estimer la longueur du pendule (qui change à 10 s).
  3. Kalman adaptatif : estimer R_v en ligne quand le capteur se dégrade (à 10 s).
"""
import numpy as np

# ------------------------------------------------------------------ le modèle (fourni)
DT = 0.02
G, LONGUEUR, FROTTEMENT, MASSE = 9.81, 0.4, 0.01, 1.0
RAD = 180 / np.pi


def f(w, l=LONGUEUR):
    """modèle d'état (Euler semi-implicite) : la vitesse d'abord, puis l'angle avec la nouvelle vitesse"""
    th, om = w[0], w[1]
    om2 = om - (G / l) * np.sin(th) * DT - FROTTEMENT / (MASSE * l ** 2) * om * DT
    return np.array([th + DT * om2, om2])


def jacobienne(w, l=LONGUEUR):
    """A = df/dw (2 x 2) ; et df/dl (vecteur), utile à l'étape 2"""
    th, om = w[0], w[1]
    c = 1 - FROTTEMENT * DT / (MASSE * l ** 2)
    a = -(G / l) * np.cos(th) * DT
    A = np.array([[1 + DT * a, DT * c],
                  [a, c]])
    dl_om = (G / l ** 2) * np.sin(th) * DT + 2 * FROTTEMENT / (MASSE * l ** 3) * om * DT
    return A, np.array([DT * dl_om, dl_om])


C = np.array([RAD, 0])


class EKF:
    """Kalman étendu de base (fourni, complet). Il garde aussi la prédiction (w_pred, P_pred)
    et la jacobienne A, utiles au lisseur."""

    def __init__(self, w0, Q, Rv):
        self.w = np.array(w0, dtype=float); self.P = 0.01 * np.eye(2)
        self.Q = np.diag(Q); self.Rv = Rv; self.k = np.zeros(2)

    def update(self, d):
        self.A, _ = jacobienne(self.w)
        self.w_pred = f(self.w)
        self.P_pred = self.A @ self.P @ self.A.T + self.Q
        self.xi = d - C @ self.w_pred                         # innovation
        self.S = self.Rv + C @ self.P_pred @ C                # sa variance
        self.k = self.P_pred @ C / self.S
        self.w = self.w_pred + self.k * self.xi
        self.P = self.P_pred - np.outer(self.k, C @ self.P_pred)


class EKFLisseur(EKF):
    """Étape 1 — EKF + lisseur RTS à retard fixe L : au temps n, on lisse sur [n - L, n]
    et l'on sort l'estimation de l'instant n - L."""

    def __init__(self, w0, Q, Rv, L):
        super().__init__(w0, Q, Rv)
        self.retard = L
        self.hist = []                     # liste des (w, P, w_pred, P_pred, A) des L + 1 derniers instants
        self.w_lisse = None

    def update(self, d):
        super().update(d)                  # filtrage (temps réel)
        self.hist.append((self.w.copy(), self.P.copy(), self.w_pred.copy(), self.P_pred.copy(), self.A.copy()))
        if len(self.hist) > self.retard + 1:
            self.hist.pop(0)
        if len(self.hist) < self.retard + 1:
            return
        # Retour RTS, du plus récent (j = L) au plus ancien (j = 0) de la fenêtre :
        #   G = P(j) A(j+1)ᵀ P_pred(j+1)⁻¹
        #   w_s(j) = w(j) + G (w_s(j+1) - w_pred(j+1))
        # avec w_s(L) = w(L) (le plus récent). Ranger w_s(0) dans self.w_lisse.
        ws = self.hist[-1][0]
        for j in range(len(self.hist) - 2, -1, -1):
            wj, Pj, _, _, _ = self.hist[j]
            _, _, wp1, Pp1, A1 = self.hist[j + 1]
            Gj = Pj @ A1.T @ np.linalg.inv(Pp1)
            ws = wj + Gj @ (ws - wp1)
        self.w_lisse = ws


class EKFAugmente:
    """Étape 2 — état augmenté w = [theta, omega, l] ; l suit une marche aléatoire de variance Ql."""

    def __init__(self, w0, Q, Rv, l0, Pl, Ql):
        self.w = np.array([w0[0], w0[1], l0], dtype=float)
        self.P = np.diag([0.01, 0.01, Pl])
        self.Q = np.diag(list(Q) + [Ql])
        self.Rv = Rv
        self.Ca = np.array([RAD, 0, 0])
        self.k = np.zeros(3)

    def update(self, d):
        # 1. prédire : (theta, omega) <- f(w, l) ; l <- l ; jacobienne 3 x 3 :
        #       [ A      dfdl ]
        #       [ 0  0    1   ]
        # 2. innovation, gain, correction avec Ca = [180/π, 0, 0]
        th, om, l = self.w
        A2, dfdl = jacobienne(self.w, l)
        A = np.eye(3); A[:2, :2] = A2; A[:2, 2] = dfdl
        w_pred = np.r_[f(self.w, l), l]
        P_pred = A @ self.P @ A.T + self.Q
        S = self.Rv + self.Ca @ P_pred @ self.Ca
        self.k = P_pred @ self.Ca / S
        self.w = w_pred + self.k * (d - self.Ca @ w_pred)
        self.P = P_pred - np.outer(self.k, self.Ca @ P_pred)


class EKFAdaptatif(EKF):
    """Étape 3 — R_v estimé en ligne à partir de l'innovation :
       var_xi(n) = a var_xi(n-1) + (1 - a) xi²(n) ;  Rv(n) = max(var_xi(n) - C P_pred Cᵀ, Rmin)."""

    def __init__(self, w0, Q, Rv0, adaptatif=False, a=0.98, Rmin=1.0):
        super().__init__(w0, Q, Rv0)
        self.adaptatif, self.a, self.Rmin = adaptatif, a, Rmin
        self.var_xi = Rv0

    def update(self, d):
        # avant de calculer le gain : si adaptatif, mettre à jour var_xi avec l'innovation, puis Rv
        self.A, _ = jacobienne(self.w)
        self.w_pred = f(self.w)
        self.P_pred = self.A @ self.P @ self.A.T + self.Q
        self.xi = d - C @ self.w_pred
        CPC = C @ self.P_pred @ C
        if self.adaptatif:
            self.var_xi = self.a * self.var_xi + (1 - self.a) * self.xi ** 2
            self.Rv = max(self.var_xi - CPC, self.Rmin)
        self.S = self.Rv + CPC
        self.k = self.P_pred @ C / self.S
        self.w = self.w_pred + self.k * self.xi
        self.P = self.P_pred - np.outer(self.k, C @ self.P_pred)


# ---------------------------------------------------------------------- réglages
ETAPE = 1

REGLAGES = {
    # étape 1 : L, retard du lissage (échantillons de 20 ms) ; L = 0 : pas de lissage
    1: dict(Q=[1e-3, 1e-2], Rv=42.1 ** 2, L=0),
    # étape 2 : l0, longueur supposée au départ (m) ; Pl, sa variance initiale ;
    #           Ql, variance de la marche aléatoire de la longueur (0 : longueur supposée constante)
    2: dict(Q=[1e-4, 1e-3], Rv=5.0 ** 2, l0=0.3, Pl=0.01, Ql=0.0),
    # étape 3 : Rv0, bruit du capteur supposé (deg²) ; adaptatif=True : R_v estimé en ligne ;
    #           a, mémoire de l'estimation (1 / (1 - a) mesures) ; Rmin, plancher de R_v
    3: dict(Q=[0, 1e-3], Rv0=25.0, adaptatif=False, a=0.98),
}

if __name__ == '__main__':
    import moteur_etat
    moteur_etat.lancer(7, ETAPE, globals(), vitesse=1)
