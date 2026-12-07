# Filtrage adaptatif en temps réel — E5e

Fiches de TP, notebooks et simulateur temps réel pour le module **Filtrage adaptatif** (E5e,
ESEO) : filtre de Wiener, RLS, LMS et NLMS, puis filtre de Kalman et, en ouverture, UKF et filtre
particulaire.

Ce module fait suite au module **Traitement numérique du signal en temps réel** (Teensy 4 +
Audio Shield) : on y retrouve le traitement par blocs de 128 échantillons, la fonction
`update()`, le buffer circulaire et le budget de calcul. Les algorithmes adaptatifs sont
écrits en **Python**, dans un simulateur qui reproduit le fonctionnement de la Teensy : les
signaux arrivent bloc par bloc, au rythme de l'horloge, votre `update()` est chronométrée et une
animation montre en direct les courbes utiles.

> Prérequis : TNS hors ligne (corrélation, convolution, transformée de Fourier), module de
> temps réel de novembre (TP4 : convolution par blocs, buffer circulaire), Python et `numpy`.

---

## Logiciels à installer *avant* la séance

- **Python 3** avec `numpy`, `scipy` et `matplotlib` : la distribution
  [Anaconda](https://www.anaconda.com/download) contient tout ;
- un éditeur pour lancer les scripts : **Spyder** (fourni avec Anaconda) ou **VS Code** ;
- **Jupyter** pour les notebooks du Jour 1 (fourni avec Anaconda).

Sous Spyder, le simulateur ouvre l'animation dans une fenêtre séparée (affichage Qt) ; aucun
réglage n'est nécessaire.

---

## Organisation du dépôt

```
filtrage-adaptatif-tempsreel/
├── README.md                      ← vous êtes ici
├── notebooks/                     Jour 1, matin : traitements hors ligne
│   ├── 1_Signaux_aleatoires.ipynb
│   ├── 2_Filtre_de_Wiener.ipynb
│   └── Mirabeau.wav               enregistrement utilisé par le notebook 2
├── tp_temps_reel/                 Simulateur temps réel, squelettes (TP3 à TP5), codes complets (TP6, TP7)
│   ├── moteur_tr.py               simulateur « audio » : blocs de 128 échantillons (TP3, TP4)
│   ├── moteur_etat.py             simulateur « capteur » : pendule mesuré à 50 Hz (TP5 à TP7)
│   ├── tp3_rls.py                 squelette du TP3 (à compléter)
│   ├── tp4_lms.py                 squelette du TP4
│   ├── tp5_kalman.py              squelette du TP5
│   ├── tp6_ukf_pf.py              TP6, code complet (ouverture : on joue sur les réglages)
│   ├── tp7_reglage.py             TP7, code complet (ouverture)
│   ├── parole.wav                 parole (TP3, annulation de bruit)
│   ├── measurement_SA.wav         mesure d'un haut-parleur, micro fixe (TP4)
│   └── measurement_SA_mob.wav     même mesure, micro reculé pendant l'enregistrement (TP4)
└── docs/
    ├── jour1/                     Fiches de TP (Markdown) — Jour 1
    │   ├── TP3_RLS.md
    │   └── TP4_LMS.md
    ├── jour2/                     Fiches de TP (Markdown) — Jour 2
    │   ├── TP5_Kalman.md
    │   ├── TP6_UKF_PF.md
    │   └── TP7_Reglage.md
    ├── diapos/                    Diapositives du cours (PDF)
    │   ├── Jour1_Wiener_RLS_LMS.pdf
    │   ├── Jour2_Kalman.pdf
    │   └── Jour2_UKF_filtre_particulaire.pdf
    ├── images/                    Schémas des fiches
    └── pdf/                       Fiches mises en page (format UPSTI), version élève
```

Les fiches existent sous deux formes : le **PDF** mis en page (format UPSTI, à imprimer) et sa
**transposition Markdown**, même contenu, pour une lecture directe sur GitHub.

---

## Travailler avec le simulateur

Chaque TP est un seul fichier Python, dans `tp_temps_reel/` : à compléter pour les TP3 à TP5 ;
complet pour les TP6 et TP7 (ouvertures), où l'on ne joue que sur les réglages. On le lance tel quel
(Spyder : *Exécuter* ; terminal : `python tp3_rls.py`) : une fenêtre s'ouvre et l'animation
démarre. Les fichiers `moteur_*.py` ne se modifient pas.

En bas de chaque fichier :

- `ETAPE` choisit l'étape du TP ;
- `REGLAGES` contient les paramètres de chaque étape ($`M`$, pas, facteur d'oubli, $`\mathbf{Q}`$,
  $`R_v`$…), à modifier au fil des questions ;
- `vitesse` (dans l'appel à `lancer`) : 1 = temps réel, 0,1 = ralenti, 0 = aussi vite que possible.

**TP3 et TP4 (audio).** Comme sur la Teensy, `update(x, d)` reçoit un bloc de 128 échantillons
de l'entrée $`x`$ et du signal désiré $`d`$, et renvoie les 128 sorties $`y`$ et erreurs $`e`$ ;
les coefficients sont rangés dans `self.w`. L'animation montre l'oscilloscope, la courbe
d'apprentissage, les coefficients, la réponse en fréquence et la **charge CPU** (temps passé
dans `update()` / durée d'un bloc).

**TP5 à TP7 (pendule).** Un pendule est mesuré par un capteur d'angle très bruité, une mesure
toutes les 20 ms ; `update(d)` reçoit une mesure et met à jour l'état estimé `self.w` (angle,
vitesse angulaire…) et sa covariance `self.P`. L'animation montre le pendule vrai et estimé,
l'angle, la vitesse (jamais mesurée), l'erreur avec la bande $`\pm 2\sigma`$ annoncée par le
filtre et la charge CPU.

Le simulateur ne dit pas si votre filtre fonctionne : **c'est à vous d'en juger** sur les
courbes. Il signale seulement les erreurs de programme.

> La charge CPU affichée est celle de Python sur votre ordinateur, pas celle de la Teensy : elle
> sert à comparer des algorithmes et des façons de les écrire.

---

## Programme — Jour 1 : de Wiener au LMS

| Séquence | Support |
|---|---|
| Cours 1 : signaux aléatoires, corrélations, matrice $`\mathbf{R}`$ | [diapositives](docs/diapos/Jour1_Wiener_RLS_LMS.pdf) |
| **TP1 — Signaux aléatoires** (notebook) | [`notebooks/1_Signaux_aleatoires.ipynb`](notebooks/1_Signaux_aleatoires.ipynb) |
| Cours 2 : filtre de Wiener | [diapositives](docs/diapos/Jour1_Wiener_RLS_LMS.pdf) |
| **TP2 — Filtre de Wiener** (notebook, débruitage) | [`notebooks/2_Filtre_de_Wiener.ipynb`](notebooks/2_Filtre_de_Wiener.ipynb) |
| Cours 3 : de Wiener au RLS | [diapositives](docs/diapos/Jour1_Wiener_RLS_LMS.pdf) |
| **TP3 — RLS en temps réel** : identification, annulation de bruit, égalisation | [`TP3`](docs/jour1/TP3_RLS.md) — `tp3_rls.py` |
| Cours 4 : LMS et NLMS | [diapositives](docs/diapos/Jour1_Wiener_RLS_LMS.pdf) |
| **TP4 — LMS et NLMS en temps réel** : identification, mesure d'un haut-parleur, micro qui recule | [`TP4`](docs/jour1/TP4_LMS.md) — `tp4_lms.py` |

## Programme — Jour 2 : filtre de Kalman, puis ouvertures

Le matin, on écrit le filtre de Kalman ; l'après-midi est consacré à des **ouvertures** : le code
est fourni et fonctionne, on joue sur les réglages, on observe et on explique.

| Séquence | Support |
|---|---|
| Cours 5 : du RLS au filtre de Kalman | [diapositives](docs/diapos/Jour2_Kalman.pdf) |
| **TP5 — Filtre de Kalman en temps réel** : le pendule, Kalman linéarisé puis étendu (EKF), à coder | [`TP5`](docs/jour2/TP5_Kalman.md) — `tp5_kalman.py` |
| Ouverture : UKF et filtre particulaire | [diapositives](docs/diapos/Jour2_UKF_filtre_particulaire.pdf) |
| **TP6 — UKF et filtre particulaire** (code fourni) : points sigma, nuage de particules, mesures aberrantes | [`TP6`](docs/jour2/TP6_UKF_PF.md) — `tp6_ukf_pf.py` |
| **TP7 — Lisser, estimer un paramètre, régler le filtre** (code fourni) : lissage à retard fixe, état augmenté, Kalman adaptatif | [`TP7`](docs/jour2/TP7_Reglage.md) — `tp7_reglage.py` |
| Présentation de travaux de recherche | — |

Les horaires détaillés sont donnés dans les diapositives ([`docs/diapos/`](docs/diapos/)).

---

## Licence

Support pédagogique sous **CC BY-NC-SA 4.0** — voir [`LICENSE.md`](LICENSE.md).
