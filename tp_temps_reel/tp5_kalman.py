"""
TP temps réel 5 — Filtre de Kalman : le pendule
E5e Filtrage adaptatif (ESEO)

Un capteur d'angle très bruité mesure un pendule ; une mesure d(n), en degrés,
arrive toutes les dt = 20 ms. À chaque mesure, le simulateur appelle
update(d), qui doit mettre à jour :
    self.w : l'état estimé [angle theta (rad), vitesse angulaire omega (rad/s)]
    self.P : sa covariance (2 x 2)
    self.k : le gain (pour l'affichage)
La vitesse angulaire n'est jamais mesurée : c'est le modèle qui permet de la
reconstruire.

Lancer ce fichier : une fenêtre s'ouvre et l'animation montre le pendule vrai et
le pendule estimé, l'angle, la vitesse, l'erreur d'estimation avec la bande
±2 sigma annoncée par P, le gain et la charge CPU. À vous de juger, sur ces
courbes, si le filtre fonctionne. moteur_etat.py et moteur_tr.py doivent être
dans le même dossier (ne pas les modifier).

Progression (changer ETAPE en bas du fichier) :
  1. Kalman, modèle linéarisé (sin θ ≈ θ) : pendule lâché à 20°.
  2. Le même filtre, pendule lâché à 90°.
  3. Kalman étendu (EKF) : on garde sin θ, on linéarise autour de l'estimation.
"""
import numpy as np

# ------------------------------------------------------------------ le modèle (connu)
DT = 0.02                       # période d'échantillonnage du capteur (s)
G = 9.81                        # pesanteur (m/s²)
LONGUEUR = 0.4                  # longueur du pendule (m)
FROTTEMENT = 0.01               # coefficient de frottement visqueux b
MASSE = 1.0                     # masse (kg)
C = np.array([180 / np.pi, 0])  # observation : d(n) = (180/π) theta(n) + v(n)


class KalmanLineaire:
    """Étapes 1 et 2 — modèle linéarisé et discrétisé par Euler :
       w(n) = A w(n-1) + q(n),  d(n) = C w(n) + v(n)."""

    def __init__(self, w0, Q, Rv):
        self.w = np.array(w0, dtype=float)          # état estimé [theta, omega], initialisé à l'état de départ
        self.P = 0.01 * np.eye(2)                   # incertitude initiale
        self.Q = np.diag(Q)                         # covariance du bruit d'état (diagonale)
        self.Rv = Rv                                # variance du bruit de mesure (deg²)
        self.A = np.array([[1, DT],
                           [-G / LONGUEUR * DT, 1 - FROTTEMENT * DT / (MASSE * LONGUEUR ** 2)]])
        self.k = np.zeros(2)

    def update(self, d):
        # 1. prédire : w(n|n-1) = A w(n-1) ;  P(n|n-1) = A P(n-1) Aᵀ + Q
        # 2. innovation : xi(n) = d(n) - C w(n|n-1)
        # 3. gain : k(n) = P(n|n-1) Cᵀ / (Rv + C P(n|n-1) Cᵀ)
        # 4. corriger : w(n) = w(n|n-1) + k(n) xi(n) ;  P(n) = P(n|n-1) - k(n) C P(n|n-1)
        #     À COMPLÉTER (np.outer(a, b) calcule a bᵀ)
        pass


class EKF(KalmanLineaire):
    """Étape 3 — Kalman étendu : on prédit avec le modèle non linéaire f,
       on propage P avec la jacobienne A(n) de f, calculée en l'estimation courante."""

    def f(self, w):
        """modèle non linéaire discrétisé par Euler : renvoie f(w)"""
        th, om = w
        #     À COMPLÉTER : theta + dt omega ; omega - (g/l) sin(theta) dt - b/(m l²) omega dt
        return np.array([th, om])

    def jacobienne(self, w):
        """A(n) = df/dw, calculée en w"""
        th, om = w
        #     À COMPLÉTER
        return np.eye(2)

    def update(self, d):
        # comme le Kalman linéarisé, mais :  w(n|n-1) = f(w(n-1)) ;  A = jacobienne(w(n-1))
        #     À COMPLÉTER
        pass


# ---------------------------------------------------------------------- réglages
ETAPE = 1

REGLAGES = {                    # Q : diagonale du bruit d'état ; Rv : bruit du capteur (deg²), affiché en haut de la fenêtre
    1: dict(Q=[1e-3, 1e-2], Rv=9.5 ** 2),
    2: dict(Q=[1e-3, 1e-2], Rv=42.1 ** 2),
    3: dict(Q=[1e-3, 1e-2], Rv=42.1 ** 2),
}

if __name__ == '__main__':
    import moteur_etat
    # vitesse = 1 : temps réel ; 0.2 : ralenti x5 ; 0 : aussi vite que possible
    moteur_etat.lancer(5, ETAPE, globals(), vitesse=1)
