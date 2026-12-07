"""
TP temps réel 3 — RLS
E5e Filtrage adaptatif (ESEO)

Comme sur la Teensy au TP4 de temps réel (novembre), les signaux arrivent par
blocs de 128 échantillons et la méthode update() est appelée à chaque bloc :

    update(x, d)  reçoit   x : 128 échantillons de l'entrée du filtre
                           d : les 128 échantillons du signal désiré correspondants
                  renvoie  y : les 128 sorties du filtre, y(n) = wᵀ x(n)
                           e : les 128 erreurs a priori, e(n) = d(n) − wᵀ(n−1) x(n)

Le filtre garde son état d'un bloc à l'autre (buffer circulaire, coefficients
self.w, matrice self.P) dans les attributs initialisés dans __init__().

Lancer ce fichier : une fenêtre s'ouvre et l'animation montre, en temps réel,
l'oscilloscope, la charge CPU, la courbe d'apprentissage, les coefficients et
la réponse en fréquence. À vous de juger, sur ces courbes, si le filtre
fonctionne. Le fichier moteur_tr.py doit être dans le même dossier (ne pas le
modifier), ainsi que parole.wav pour l'étape 2.

Progression (changer ETAPE en bas du fichier) :
  1. RLS : identification d'un système inconnu, qui change au bout de 6 s (λ, coût).
  2. RLS : annulation de bruit avec un capteur de référence, sur de la parole ;
     la référence est déplacée au bout de 6 s. Fichiers à écouter à la fin.
  3. RLS : égalisation d'un canal de transmission qui change au bout de 5 s
     (choisir le retard du signal désiré).
"""
import numpy as np


class RLS:
    """RLS avec facteur d'oubli lambda ; P(0) = I / delta."""

    def __init__(self, M, lam, delta):
        self.M = M                          # nombre de coefficients
        self.lam = lam                      # facteur d'oubli (1 : mémoire infinie)
        self.w = np.zeros(M)                # coefficients, initialisés à 0
        self.P = np.eye(M) / delta          # inverse de la « fausse » autocorrélation de départ delta I
        L = 1 << M.bit_length()             # taille du buffer circulaire : puissance de 2, plus grande que M
        self.L = L
        self.buf = np.zeros(L)              # buffer circulaire des entrées
        self.iw = 0                         # index d'écriture
        self.k = np.arange(M)               # 0, 1, ..., M-1

    def update(self, x, d):
        y = np.zeros(len(x))
        e = np.zeros(len(x))
        for n in range(len(x)):
            # 1. écrire x(n) dans le buffer, lire le vecteur x(n) (comme au TP4 de temps réel, en novembre)
            # 2. erreur a priori : xi(n) = d(n) - wᵀ(n-1) x(n)  (c'est e(n), et y(n) = wᵀ(n-1) x(n))
            # 3. gain : k(n) = P(n-1) x(n) / (lambda + xᵀ(n) P(n-1) x(n))
            # 4. P(n) = (P(n-1) - k(n) xᵀ(n) P(n-1)) / lambda
            # 5. w(n) = w(n-1) + k(n) xi(n), puis avancer l'index d'écriture
            #     À COMPLÉTER
            #     Astuce : P est symétrique, donc xᵀ(n) P(n-1) = (P(n-1) x(n))ᵀ : un seul produit
            #     matrice-vecteur u = P @ xn suffit ; np.outer(a, b) calcule a bᵀ.
            pass
        return y, e


# ---------------------------------------------------------------------- réglages
ETAPE = 1

REGLAGES = {                        # M : coefficients ; lam : facteur d'oubli ; delta : P(0) = I / delta
    1: dict(M=32, lam=1.0, delta=0.01),
    2: dict(M=32, lam=1.0, delta=0.01),
    3: dict(M=15, lam=1.0, delta=0.01, retard=0),   # retard : d(n) = s(n - retard)
}

if __name__ == '__main__':
    import moteur_tr
    # vitesse = 1 : temps réel ; 0.1 : ralenti x10 ; 0 : aussi vite que possible
    moteur_tr.lancer(ETAPE, globals(), vitesse=1, tp=3)
