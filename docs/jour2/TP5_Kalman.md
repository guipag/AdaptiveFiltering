# TP5 — Filtre de Kalman en temps réel : le pendule

> **Fiche imprimable : [`docs/pdf/TP5_Kalman_temps_reel_eleve.pdf`](../pdf/TP5_Kalman_temps_reel_eleve.pdf)** (mise en page UPSTI).
> Ce Markdown en est la transposition **version élève** : même contenu, sans les corrigés.

**Jour 2 · Durée : 1 h 30 · Travail individuel**

---

## Problématique

Un capteur d’angle très bruité mesure un pendule ; la vitesse angulaire n’est jamais mesurée. Peut-on, à chaque nouvelle mesure et en quelques microsecondes, retrouver l’angle **et** la vitesse ? Le filtre de Kalman, démontré au cours 5 à partir du RLS, combine un **modèle** du pendule et les **mesures**. On l’écrit dans une fonction `update()` appelée à chaque mesure, puis on l’étend au cas non linéaire.

## Objectifs

- Écrire un filtre de Kalman en temps réel, mesure après mesure ;

- Interpréter la prédiction, l’innovation, le gain et la covariance $`\mathbf{P}`$ ;

- Régler $`\mathbf{Q}`$ et $`R_v`$ et comprendre leur rôle ;

- Voir les limites du modèle linéarisé et écrire le **Kalman étendu** (EKF).

## Prérequis

- Cours 5 : du RLS au filtre de Kalman, équation d’état, EKF ;

- TP3 et TP4 : simulateur temps réel, fonction `update()`.

> **Matériel et logiciels.** Python 3 avec `numpy`, `scipy` et `matplotlib`. Dans le dossier `tp_temps_reel/` : `moteur_etat.py` et `moteur_tr.py` (le simulateur, à ne pas modifier), `tp5_kalman.py` (votre fichier). Lancer `tp5_kalman.py`.

## Le simulateur (fourni)

`moteur_etat.py` simule un pendule réel (équation non linéaire complète, intégrée finement) : masse 1 kg, longueur 40 cm, frottement visqueux $`b = 0{,}01`$. Un capteur d'angle fournit une mesure $`d(n)`$, en degrés, toutes les $`dt = 20`$ ms (50 Hz), avec un bruit blanc gaussien d'écart-type $`\sigma_v`$ : rapport signal sur bruit de 1 dB, la mesure est **très** bruitée. À chaque mesure, le simulateur appelle `update(d)` au rythme de l'horloge ; elle met à jour `self.w` (état estimé $`[\theta, \omega]`$, en rad et rad/s), `self.P` (sa covariance) et `self.k` (le gain, pour l'affichage). La charge CPU est le temps passé dans `update()` divisé par $`dt`$.

![fenetre_tp5](../images/fenetre_tp5.png)

Fenêtre du squelette (étape 1), avant que `update()` soit écrite : le pendule vrai et estimé, l’angle (mesures en gris), la vitesse, l’**erreur** d’angle avec la bande $`\pm 2\sigma`$ que le filtre *annonce* par $`\mathbf{P}`$, le gain, la charge CPU et les erreurs RMS. À vous de juger si le filtre fonctionne.

## Rappels : le modèle et le filtre de Kalman

![pendule_schema](../images/pendule_schema.png)

#### Modèle.

$`\ddot\theta = -\frac{g}{l}\sin\theta - \frac{b}{ml^2}\,\dot\theta`$. Pour de petits angles, $`\sin\theta \approx \theta`$ ; discrétisé par Euler, avec $`\mathbf{w} = [\theta, \omega]^\top`$ : 

```math
\mathbf{w}(n) = \underbrace{\begin{bmatrix}1 & dt\\ -\frac{g\,dt}{l} & 1-\frac{b\,dt}{ml^2}\end{bmatrix}}_{\mathbf{A}}\mathbf{w}(n-1) + \mathbf{q}(n),
\qquad
d(n) = \underbrace{\begin{bmatrix}\frac{180}{\pi} & 0\end{bmatrix}}_{\mathbf{C}}\mathbf{w}(n) + v(n).
```

 $`\mathbf{q}`$ représente tout ce que le modèle ne décrit pas (covariance $`\mathbf{Q}`$), $`v`$ le bruit du capteur (variance $`R_v = \sigma_v^2`$, qui se mesure).

#### Filtre de Kalman.

Prédiction par le modèle, puis correction par la mesure, avec les équations du RLS : 

```math
\left\{
\begin{aligned}
    \hat{\mathbf{w}}(n|n-1) &= \mathbf{A}\,\hat{\mathbf{w}}(n-1), &
    \mathbf{P}(n|n-1) &= \mathbf{A}\,\mathbf{P}(n-1)\,\mathbf{A}^\top + \mathbf{Q}\\
    \xi(n) &= d(n) - \mathbf{C}\,\hat{\mathbf{w}}(n|n-1), &
    \mathbf{k}(n) &= \frac{\mathbf{P}(n|n-1)\,\mathbf{C}^\top}{R_v + \mathbf{C}\,\mathbf{P}(n|n-1)\,\mathbf{C}^\top}\\
    \hat{\mathbf{w}}(n) &= \hat{\mathbf{w}}(n|n-1) + \mathbf{k}(n)\,\xi(n), &
    \mathbf{P}(n) &= \mathbf{P}(n|n-1) - \mathbf{k}(n)\,\mathbf{C}\,\mathbf{P}(n|n-1)
\end{aligned}\right.
```

![kalman_observateur](../images/kalman_observateur.png)

## Étape 1 – Kalman linéarisé, petits angles

Le pendule est lâché à 20° ; $`\sigma_v = 9{,}5`$° ; $`\hat{\mathbf{w}}(0) = [20°, 0]`$, $`\mathbf{P}(0) = 0{,}01\,\mathbf{I}`$, $`\mathbf{Q} = \operatorname{diag}(10^{-3}, 10^{-2})`$, $`R_v = \sigma_v^2`$.

- **Q1.** Compléter `KalmanLineaire.update()` (squelette ci-dessous) et lancer avec `ETAPE = 1`. Comparer l’erreur RMS sur l’angle à celle de la mesure brute.

- **Q2.** La vitesse n’est jamais mesurée : comment le filtre l’estime-t-il ?

- **Q3.** L’erreur reste-t-elle dans la bande $`\pm 2\sigma`$ annoncée par $`\mathbf{P}`$ ? Comment évolue le gain ? Pourquoi devient-il constant ?

- **Q4.** Remplir le tableau en modifiant `REGLAGES[1]` : $`R_v = 10`$ (on croit le capteur bien meilleur qu'il n'est), $`\mathbf{Q}`$ divisé par 100, $`\mathbf{Q}`$ multiplié par 100. Interpréter.

| réglage                | erreur RMS angle | erreur RMS vitesse | $`k_\theta`$ final | bande $`\pm2\sigma`$ finale |
|:-----------------------|:----------------:|:------------------:|:----------------:|:-------------------------:|
| référence              |                  |                    |                  |                           |
| $`R_v = 10`$             |                  |                    |                  |                           |
| $`\mathbf{Q}/100`$       |                  |                    |                  |                           |
| $`\mathbf{Q}\times 100`$ |                  |                    |                  |                           |

## Étape 2 – Le même filtre, pendule lâché à 90°

$`\sigma_v = 42{,}1`$° (rapport signal sur bruit toujours de 1 dB), $`R_v = \sigma_v^2`$.

- **Q5.** Lancer `ETAPE = 2` (même classe). Où l’estimation se dégrade-t-elle le plus ? Relever l’erreur RMS sur les 5 premières secondes et sur la fin. Expliquer à l’aide de la figure ci-dessous.

![ekf_linearisation](../images/ekf_linearisation.png)

## Étape 3 – Kalman étendu (EKF)

On garde le modèle non linéaire pour prédire l’état, et l’on ne linéarise que pour propager la covariance, autour de l’estimation courante : 

```math
\hat{\mathbf{w}}(n|n-1) = \mathbf{f}\bigl(\hat{\mathbf{w}}(n-1)\bigr), \quad
\mathbf{f}(\mathbf{w}) = \begin{bmatrix}\theta + dt\,\omega\\ \omega - \frac{g\,dt}{l}\sin\theta - \frac{b\,dt}{ml^2}\,\omega\end{bmatrix},
\quad
\mathbf{A}(n) = \left.\frac{\partial\mathbf{f}}{\partial\mathbf{w}}\right|_{\hat{\mathbf{w}}(n-1)} =
\begin{bmatrix}1 & dt\\ -\frac{g\,dt}{l}\cos\hat\theta & 1-\frac{b\,dt}{ml^2}\end{bmatrix}.
```

- **Q6.** Compléter `EKF.f()`, `EKF.jacobienne()` et `EKF.update()`, lancer `ETAPE = 3` et comparer à l’étape 2.

- **Q7.** Observer le gain : pourquoi oscille-t-il maintenant ?

- **Q8.** Diviser $`\mathbf{Q}`$ par 100. Que se passe-t-il ? Pourquoi $`\mathbf{Q}`$ ne peut-il pas être trop petit, même si le pendule n’est soumis à aucune perturbation ?

- **Q9.** Relever le temps de calcul d’un appel à `update()`. Combien de filtres de ce type pourrait-on faire tourner à 50 Hz ? Et à 44,1 kHz ?

## Livrables

- Fichier `tp5_kalman.py` complété ;

- Tableau de Q4 commenté ; réponses argumentées aux questions.

> **Pour aller plus loin.** Le TP6 remplace la linéarisation par des points bien choisis (UKF), puis par un nuage de particules (filtre particulaire). Le TP7 estime la longueur du pendule en même temps que son état, et règle $`R_v`$ automatiquement.
