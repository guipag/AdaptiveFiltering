"""
TP temps réel 4 — LMS et NLMS
E5e Filtrage adaptatif (ESEO)

Comme sur la Teensy en novembre, les signaux arrivent par blocs de 128
échantillons, et la méthode update() est appelée à chaque bloc :

    update(x, d)  reçoit   x : 128 échantillons de l'entrée du filtre
                           d : les 128 échantillons du signal désiré correspondants
                  renvoie  y : les 128 sorties du filtre, y(n) = wᵀ x(n)
                           e : les 128 erreurs, e(n) = d(n) − y(n)

Le filtre garde son état d'un bloc à l'autre (buffer circulaire, comme au TP4 de
temps réel en novembre, coefficients, index d'écriture) dans les attributs self.xxx, initialisés dans __init__()
(l'équivalent de setup()). Les coefficients sont toujours rangés dans self.w :
le moteur les lit pour les afficher.

Lancer ce fichier (Spyder, VS Code, ou « python tp4_lms.py ») : une fenêtre
s'ouvre et l'animation montre, en temps réel, l'oscilloscope, la charge CPU,
la courbe d'apprentissage, les coefficients et la réponse en fréquence. À
vous de juger, sur ces courbes, si le filtre fonctionne et quand passer à
l'étape suivante. Le fichier moteur_tr.py doit être dans le même
dossier (ne pas le modifier), ainsi que measurement_SA.wav et
measurement_SA_mob.wav pour les étapes 4 et 5.

Progression (changer ETAPE en bas du fichier) :
  1. LMS : identification d'un système inconnu, qui change au bout de 6 s.
  2. LMS : le niveau d'entrée est multiplié par 4 au bout de 4 s. Que se passe-t-il ?
  3. NLMS : même scénario qu'à l'étape 2.
  4. NLMS : mesure réelle d'un haut-parleur en salle semi-anéchoïque, micro à 1 m
     (fe = 44,1 kHz) : choisir M.
  5. NLMS : même mesure, mais le micro recule pendant l'enregistrement (fe = 51,2 kHz) :
     le filtre doit suivre un système qui change. Choisir le pas.
"""
import numpy as np


class LMS:
    """Étapes 1 et 2 — LMS : w(n+1) = w(n) + mu e(n) x(n)."""

    def __init__(self, M, mu):
        self.M = M                          # nombre de coefficients
        self.mu = mu                        # pas
        self.w = np.zeros(M)                # coefficients w_0 ... w_{M-1}, initialisés à 0
        L = 1 << M.bit_length()             # taille du buffer circulaire : puissance de 2, plus grande que M
        self.L = L
        self.buf = np.zeros(L)              # buffer circulaire des entrées (TP4 de temps réel, novembre)
        self.iw = 0                         # index d'écriture : case où ranger le prochain x(n)
        self.k = np.arange(M)               # 0, 1, ..., M-1 (pratique pour indexer)

    def update(self, x, d):
        y = np.zeros(len(x))
        e = np.zeros(len(x))
        for n in range(len(x)):
            # 1. écrire x(n) dans le buffer, case iw
            # 2. filtrer : y(n) = somme des w_k x(n-k), k = 0..M-1 ; x(n-k) est dans la case (iw - k) & (L - 1)
            # 3. comparer : e(n) = d(n) - y(n)
            # 4. adapter : w <- w + mu e(n) x(n)
            # 5. avancer l'index d'écriture (circulairement)
            #     À COMPLÉTER
            #     Deux façons de lire x(n-k) dans le buffer :
            #       - une boucle « for k in range(self.M) », comme en C sur la Teensy ;
            #       - d'un coup, avec numpy : xn = self.buf[(self.iw - self.k) & (self.L - 1)]
            #     Essayer les deux et comparer la charge CPU !
            pass
        return y, e


class NLMS(LMS):
    """Étapes 3 à 5 — NLMS : w(n+1) = w(n) + mu / (eps + ||x(n)||²) e(n) x(n), 0 < mu < 2."""

    def __init__(self, M, mu, eps=1e-6):
        super().__init__(M, mu)
        self.eps = eps
        self.p = 0.0                        # puissance glissante ||x(n)||² (pour le bonus)

    def update(self, x, d):
        y = np.zeros(len(x))
        e = np.zeros(len(x))
        for n in range(len(x)):
            # comme le LMS, avec le pas divisé par eps + ||x(n)||²
            # Bonus : mettre à jour ||x(n)||² en O(1), sans recalculer la somme :
            #   ||x(n)||² = ||x(n-1)||² + x²(n) - x²(n-M), x(n-M) étant dans la case (iw - M) & (L - 1)
            #     À COMPLÉTER
            pass
        return y, e


# ---------------------------------------------------------------------- réglages
ETAPE = 1

REGLAGES = {                    # M : nombre de coefficients ; mu : pas (LMS) ou pas normalisé (NLMS)
    1: dict(M=32, mu=0.005),    # borne du LMS : mu < 2 / (M sigma_x²), ici sigma_x² = 1
    2: dict(M=32, mu=0.005),
    3: dict(M=32, mu=0.1),      # NLMS : 0 < mu < 2
    4: dict(M=128, mu=0.1),     # M à choisir : le micro est à 1 m du haut-parleur...
    5: dict(M=512, mu=0.05),    # le micro part de 1 m et recule de plus d'un mètre
}

if __name__ == '__main__':
    import moteur_tr
    # vitesse = 1 : temps réel ; 0.1 : ralenti x10 (pour voir converger) ; 0 : aussi vite que possible
    moteur_tr.lancer(ETAPE, globals(), vitesse=1)
