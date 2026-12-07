# TP7 — Lisser, estimer un paramètre, régler le filtre

> **Fiche imprimable : [`docs/pdf/TP7_Reglage_temps_reel_eleve.pdf`](../pdf/TP7_Reglage_temps_reel_eleve.pdf)** (mise en page UPSTI).
> Ce Markdown en est la transposition **version élève** : même contenu, sans les corrigés.

**Jour 2 (après-midi, ouverture) · Durée : 1 h · Code fourni**

---

## Problématique

Un filtre de Kalman est causal : au temps $`n`$, il n'utilise que les mesures jusqu'à $`n`$. Combien gagnerait-on à **attendre** un peu les mesures suivantes ? Et quand un paramètre du modèle est mal connu, ou quand le capteur se dégrade, le filtre peut-il **s'adapter** tout seul ? On reprend le pendule des TP5 et TP6 et l'on traite trois questions de mise en œuvre : le lissage à retard fixe, l'estimation d'un paramètre par état augmenté, et le réglage en ligne de $`R_v`$ à partir de l’innovation. Le code est **fourni et fonctionne** : on joue sur les réglages, on observe, on explique.

## Objectifs

- Comprendre un lisseur de Rauch–Tung–Striebel à retard fixe, en temps réel, et mesurer le compromis entre retard et précision ;

- Estimer la longueur du pendule en l’ajoutant à l’état ; relier $`Q_l`$ au facteur d’oubli du RLS ;

- Utiliser l’innovation pour juger et régler un filtre sans connaître la vérité.

## Prérequis

- Cours 5 : filtre de Kalman, EKF ;

- TP5 : le pendule, le simulateur `moteur_etat.py`.

> **Matériel et logiciels.** Dans le dossier `tp_temps_reel/` : `moteur_etat.py` et `moteur_tr.py` (à ne pas modifier), `tp7_reglage.py` (code complet : on ne modifie que `ETAPE` et `REGLAGES`, dont les clés sont décrites en commentaire). Le modèle d’état `f` et sa jacobienne sont fournis (schéma d’Euler semi-implicite, stable : on calcule d’abord la nouvelle vitesse, puis l’angle avec cette vitesse), ainsi qu’un EKF complet (classe `EKF`).

## Étape 1 – Lissage à retard fixe

#### Filtrer ou lisser.

Le filtre estime $`\mathbf{w}(n)`$ avec les mesures jusqu'à $`n`$. Le **lisseur** de Rauch–Tung–Striebel (RTS) utilise aussi les mesures suivantes : après un passage du filtre, on remonte le temps, 

```math
\mathbf{G}(j) = \mathbf{P}(j)\,\mathbf{A}^\top(j+1)\,\mathbf{P}^{-1}(j+1|j), \qquad
\hat{\mathbf{w}}_s(j) = \hat{\mathbf{w}}(j) + \mathbf{G}(j)\,\bigl(\hat{\mathbf{w}}_s(j+1) - \hat{\mathbf{w}}(j+1|j)\bigr).
```

 En temps réel, on ne connaît pas tout le futur, mais on peut **attendre** $`L`$ échantillons : au temps $`n`$, on lisse sur la fenêtre $`[n-L, n]`$ (en partant de $`\hat{\mathbf{w}}_s(n) = \hat{\mathbf{w}}(n)`$) et l'on sort l'estimation de l'instant $`n - L`$. C'est le **lissage à retard fixe** : on échange de la latence contre de la précision, comme pour le choix de la taille de bloc en novembre. Le simulateur trace l'estimation lissée (en vert) à sa date, donc en retard de $`L`$.

- **Q1.** Lancer `ETAPE = 1` avec $`L = 0`$ (pas de lissage), puis $`L = 50`$. Dans `EKFLisseur.update()`, repérer la fenêtre des $`L+1`$ derniers instants et le retour RTS. Que voit-on sur l’estimation lissée ?

- **Q2.** Remplir le tableau pour $`L = 0`$, 5, 10, 25, 50 et 100 (erreur RMS de l’angle, filtré et lissé, et charge CPU).

- **Q3.** Combien de retard faut-il accepter pour obtenir l’essentiel du gain ? Le relier à la période du pendule. Pour un traitement audio en temps réel, quel retard serait acceptable ?

|                       |     |     |     |     |     |     |
|:----------------------|:---:|:---:|:---:|:---:|:---:|:---:|
| $`L`$ (échantillons)    |  0  |  5  | 10  | 25  | 50  | 100 |
| retard (ms)           |     |     |     |     |     |     |
| erreur RMS lissée (°) |     |     |     |     |     |     |
| charge CPU (%)        |     |     |     |     |     |     |

## Étape 2 – Estimer un paramètre : la longueur du pendule

La longueur $`l`$ est maintenant **inconnue** : on la croit égale à 30 cm, elle vaut 40 cm ; à 10 s, le fil est raccourci à 30 cm. Le capteur est plus précis ($`\sigma_v = 5`$°). On ajoute $`l`$ à l'état, avec une marche aléatoire de variance $`Q_l`$ : 

```math
\mathbf{w}(n) = \begin{bmatrix}\theta(n)\\ \omega(n)\\ l(n)\end{bmatrix},\qquad
l(n) = l(n-1) + q_l(n),\qquad
\mathbf{A}(n) = \begin{bmatrix}\mathbf{A}_{2\times2} & \partial\mathbf{f}/\partial l\\ 0 \quad 0 & 1\end{bmatrix},\qquad
\mathbf{C} = \begin{bmatrix}\frac{180}{\pi} & 0 & 0\end{bmatrix}.
```

 La fonction `jacobienne(w, l)` renvoie $`\mathbf{A}_{2\times2}`$ et $`\partial\mathbf{f}/\partial l`$. Le simulateur trace $`\hat l`$ et sa bande $`\pm 2\sigma`$.

- **Q4.** Lancer `ETAPE = 2` avec $`Q_l = 0`$ ; repérer la jacobienne $`3\times3`$ dans `EKFAugmente.update()`. Combien de temps faut-il pour connaître la longueur ? Que se passe-t-il à 10 s ? Que dit la bande $`\pm2\sigma`$ ?

- **Q5.** Recommencer avec $`Q_l = 10^{-6}`$, $`10^{-5}`$ et $`10^{-4}`$ : longueur estimée et erreur avant et après le changement. Quel est le rôle de $`Q_l`$ ? Le comparer au facteur d'oubli $`\lambda`$ du RLS.

- **Q6.** Si le pendule était lâché à 5° au lieu de 90°, l’estimation de $`l`$ serait-elle aussi rapide ? (Penser à l'**observabilité**.) Que faudrait-il ajouter à l'état pour estimer aussi le frottement $`b`$ ?

## Étape 3 – Régler le filtre tout seul : le Kalman adaptatif

#### L’innovation dit si le filtre est bien réglé.

Si le modèle et les covariances sont justes, l’innovation $`\xi(n) = d(n) - \mathbf{C}\,\hat{\mathbf{w}}(n|n-1)`$ est blanche, de variance $`S(n) = \mathbf{C}\,\mathbf{P}(n|n-1)\,\mathbf{C}^\top + R_v`$. On peut donc estimer $`R_v`$ en ligne : 

```math
\hat\sigma_\xi^2(n) = a\,\hat\sigma_\xi^2(n-1) + (1-a)\,\xi^2(n),\qquad
\hat R_v(n) = \max\bigl(\hat\sigma_\xi^2(n) - \mathbf{C}\,\mathbf{P}(n|n-1)\,\mathbf{C}^\top,\ R_{\min}\bigr).
```

 La moyenne récursive est encore celle du détecteur d’enveloppe du compresseur de novembre et du facteur d’oubli du RLS : mémoire de $`1/(1-a)`$ échantillons.

#### Scénario.

Le capteur se dégrade à 10 s : son écart-type passe de 5° à 25°. Pour isoler la question du réglage de $`R_v`$, le pendule est ici simulé **avec le modèle du filtre**, secoué par un petit couple aléatoire de covariance $`\mathbf{Q}`$ connue : seul $`R_v`$ est inconnu. Le simulateur trace le $`R_v`$ utilisé par le filtre (`self.Rv`) et la vraie variance.

- **Q7.** Lancer `ETAPE = 3`. Repérer dans `EKFAdaptatif.update()` où $`R_v`$ est estimé. Comparer trois filtres : $`R_v = 25`$ fixe, $`R_v = 625`$ fixe (`Rv0`, `adaptatif=False`), adaptatif (`adaptatif=True`, $`a = 0{,}98`$). Relever l’erreur RMS d’angle avant et après la dégradation.

- **Q8.** Quel est le rôle de $`a`$ ? Essayer $`a = 0{,}9`$ et $`a = 0{,}998`$.

- **Q9.** Pourquoi ce réglage automatique serait-il faussé si le modèle n’était pas exact (pendule réel, étapes 1 et 2) ?

## Livrables

- Réglages essayés et observations ;

- Tableaux de Q2, Q5 et Q7 commentés ; réponses argumentées aux questions.
