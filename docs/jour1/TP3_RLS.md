# TP3 — RLS en temps réel

> **Fiche imprimable : [`docs/pdf/TP3_RLS_temps_reel_eleve.pdf`](../pdf/TP3_RLS_temps_reel_eleve.pdf)** (mise en page UPSTI).
> Ce Markdown en est la transposition **version élève** : même contenu, sans les corrigés.

**Jour 1 · Durée : 2 h · Travail individuel**

---

## Problématique

Le filtre de Wiener est optimal, mais il suppose connues les statistiques $`\mathbf{R}`$ et $`\mathbf{p}`$ et fige la solution une fois pour toutes. Le RLS calcule cette solution au fil des échantillons, en quelques centaines d’échantillons quelle que soit l’entrée, mais coûte $`M^2`$ opérations par échantillon. Peut-on le faire tourner **en temps réel** ? Comment lui faire **oublier** le passé quand le système change ? On l'écrit dans une fonction `update()`, comme sur la Teensy, et on l’utilise pour identifier un système, retirer un bruit de la parole grâce à un capteur de référence, puis égaliser un canal de transmission.

## Objectifs

- Programmer le **RLS** au fil des échantillons, dans une fonction appelée par blocs ;

- Relier le facteur d’oubli $`\lambda`$ à la mémoire du filtre et au compromis entre suivi et précision ;

- Constater le coût en $`M^2`$ face au budget temps réel, et la fragilité numérique de $`\mathbf{P}`$ ;

- Mettre en œuvre deux configurations du cours : l’**annulation de bruit** et l’**égalisation** (modélisation inverse).

## Prérequis

- Cours 3 : moindres carrés pondérés, facteur d’oubli, lemme d’inversion, RLS ;

- Notebook 2 : filtre de Wiener, équations normales $`\mathbf{R}\,\mathbf{w}_o = \mathbf{p}`$ ;

- TP4 de temps réel (novembre) : convolution par blocs, buffer circulaire, fonction `update()` ;

- Python : classes, tableaux `numpy`.

> **Matériel et logiciels.** Python 3 avec `numpy`, `scipy` et `matplotlib`, Spyder ou VS Code. Dans le dossier `tp_temps_reel/` : `moteur_tr.py` (le simulateur, à ne pas modifier), `tp3_rls.py` (votre fichier) et `parole.wav`. Lancer `tp3_rls.py` : une fenêtre s’ouvre et l’animation démarre.

## Le simulateur temps réel (fourni)

Comme la bibliothèque audio de la Teensy, `moteur_tr.py` découpe les signaux en blocs de $`B = 128`$ échantillons et appelle, à chaque bloc, la méthode `update(x, d)` de votre filtre, au rythme de l'horloge. Elle reçoit 128 échantillons de l'entrée $`x`$ et du désiré $`d`$ et renvoie les 128 sorties $`y`$ et erreurs $`e`$ ; les coefficients sont rangés dans `self.w`, la matrice $`\mathbf{P}`$ dans `self.P`. Le simulateur chronomètre chaque appel et affiche la **charge CPU** : le temps passé dans `update()` divisé par la durée d'un bloc (2,90 ms à 44,1 kHz). Au-delà de 100 %, le temps réel n'est plus tenu. Les réglages ($`M`$, $`\lambda`$, $`\delta`$) sont dans le dictionnaire `REGLAGES`, en bas du fichier, avec le choix de l'étape `ETAPE`.

![fenetre_tp3](../images/fenetre_tp3.png)

La fenêtre ci-dessus est celle du squelette (étape 2), avant que `update()` soit écrite : oscilloscope, charge CPU, courbe d’apprentissage, coefficients et réponse en fréquence, comparés au système quand il est connu. Le simulateur ne dit pas si votre filtre fonctionne : **c’est à vous d’en juger** sur ces courbes.

> **Attention.** La charge affichée est celle de Python sur votre ordinateur, pas celle de la Teensy : elle sert à **comparer** des algorithmes et des réglages.

## Rappels : le RLS

Au temps $`n`$, on ne connaît que les échantillons jusqu'à $`n`$. Le RLS minimise les moindres carrés pondérés 

```math
J(n) = \sum_{i=0}^{n} \lambda^{n-i}\, e^2(i), \qquad 0 < \lambda \leq 1,
```

 dont la solution vérifie $`\mathbf{\Phi}(n)\,\mathbf{w}(n) = \mathbf{z}(n)`$, avec $`\mathbf{\Phi}(n) = \lambda\mathbf{\Phi}(n-1) + \mathbf{x}(n)\mathbf{x}^\top(n)`$ et $`\mathbf{z}(n) = \lambda\mathbf{z}(n-1) + \mathbf{x}(n)\,d(n)`$. Le lemme d'inversion met à jour directement $`\mathbf{P}(n) = \mathbf{\Phi}^{-1}(n)`$, sans inverser de matrice : 

```math
\left\{
\begin{aligned}
    \xi(n) &= d(n) - \mathbf{w}^\top(n-1)\,\mathbf{x}(n) &&\text{erreur a priori}\\
    \mathbf{k}(n) &= \frac{\mathbf{P}(n-1)\,\mathbf{x}(n)}{\lambda + \mathbf{x}^\top(n)\,\mathbf{P}(n-1)\,\mathbf{x}(n)} &&\text{gain}\\
    \mathbf{P}(n) &= \frac{1}{\lambda}\left[\mathbf{P}(n-1) - \mathbf{k}(n)\,\mathbf{x}^\top(n)\,\mathbf{P}(n-1)\right]\\
    \mathbf{w}(n) &= \mathbf{w}(n-1) + \mathbf{k}(n)\,\xi(n)
\end{aligned}\right.
\qquad \mathbf{w}(0) = \mathbf{0},\quad \mathbf{P}(0) = \delta^{-1}\mathbf{I}.
```

 Le poids d’un échantillon d’âge $`n-i`$ vaut $`\lambda^{n-i}`$ : la mémoire du filtre est d'environ $`N_{\text{eff}} = 1/(1-\lambda)`$ échantillons (affichée sur la courbe d'apprentissage). Coût : environ $`3M^2`$ à $`4M^2`$ multiplications par échantillon et $`M^2`$ cases mémoire.

## Étape 1 – Identification d’un système qui change

L’entrée $`x(n)`$ est un bruit blanc de variance 1 à 44,1 kHz. Le système inconnu est un filtre RIF de 24 coefficients (un trajet direct et deux réflexions) ; sa sortie est mesurée avec un bruit à 30 dB de RSB. Le système change brutalement à 6 s. Le filtre adaptatif a $`M = 32`$ coefficients.

- **Q1.** Compléter `RLS.update()` (squelette ci-dessous) et lancer avec `ETAPE = 1`, $`\lambda = 1`$. Combien de temps faut-il pour identifier le système ? Comparer à l’ordre de grandeur annoncé en cours. Vers quoi tend $`\mathbf{w}`$ avec $`\lambda = 1`$ (penser au filtre de Wiener du notebook 2) ?

- **Q2.** Que se passe-t-il après le changement de système ? Expliquer à partir de $`J(n)`$.

- **Q3.** Recommencer avec $`\lambda = 0{,}999`$, puis $`0{,}99`$ et $`0{,}95`$. Si le filtre diverge au bout de quelques secondes, afficher `np.max(np.abs(self.P - self.P.T))` : que constatez-vous ? Proposer un remède (cours 3, « fragile en float »).

- **Q4.** Remplir le tableau. Relier le temps de suivi à $`N_{\text{eff}}`$. Quel est le prix d'un $`\lambda`$ trop petit ?

- **Q5.** Relever la charge CPU pour $`M = 16`$, 32 et 64 ($`\lambda = 0{,}999`$). Comparer au simple filtrage RIF à coefficients fixes du TP4 de temps réel (novembre). Combien de coefficients le RLS pourrait-il avoir sur la Teensy (13 600 cycles par échantillon, en comptant un cycle par multiplication) ?

| $`\lambda`$ | $`N_{\text{eff}}`$ (éch. et ms) | écart avant 6 s | temps de suivi après 6 s | écart final |
|:----------|:-----------------------------:|:---------------:|:------------------------:|:-----------:|
| 1         |                               |                 |                          |             |
| 0,999     |                               |                 |                          |             |
| 0,99      |                               |                 |                          |             |
| 0,95      |                               |                 |                          |             |

## Étape 2 – Annulation de bruit avec un capteur de référence

![c_annulation](../images/c_annulation.png)

Un micro principal capte de la parole $`s(n)`$ (extrait de l'enregistrement « Mirabeau », rééchantillonné à 16 kHz) mêlée au bruit d'une machine ; un second capteur, placé près de la machine, ne capte que le bruit : c'est la **référence** $`x(n)`$. Le bruit arrive au micro principal par un chemin acoustique inconnu, de réponse $`\mathbf{p}`$ : 

```math
d(n) = s(n) + (\mathbf{p} * x)(n), \qquad y(n) = \mathbf{w}^\top\mathbf{x}(n) \approx (\mathbf{p}*x)(n),
\qquad \boxed{e(n) = d(n) - y(n) \approx s(n)}.
```

 **L’erreur est la sortie utile.** À 6 s, la référence est déplacée : le chemin change. La courbe d’apprentissage affiche le **bruit résiduel** $`|e - s|^2 / |\mathbf{p} * x|^2`$ ; à la fin, le simulateur écrit `tp3_etape2_micro.wav` (le micro principal) et `tp3_etape2_sortie.wav` (la sortie $`e`$), à écouter.

- **Q6.** Lancer `ETAPE = 2` avec $`\lambda = 1`$. Écouter les deux fichiers. Que se passe-t-il à 6 s ?

- **Q7.** Remplir le tableau pour $`\lambda = 1`$, 0,999 et 0,99. Pourquoi le bruit résiduel est-il moins bon avec un $`\lambda`$ plus petit quand rien ne bouge ? (Penser au rôle de la parole dans $`d`$ pour le filtre.)

- **Q8.** Ce n’est pas du contrôle actif de bruit : pourquoi ?

| $`\lambda`$ | bruit résiduel avant 6 s | bruit résiduel après 6 s |
|:----------|:------------------------:|:------------------------:|
| 1         |                          |                          |
| 0,999     |                          |                          |
| 0,99      |                          |                          |

## Étape 3 – Égalisation d’un canal

![c_inverse](../images/c_inverse.png)

Un émetteur envoie des symboles $`s(n) = \pm 1`$ (8000 symboles par seconde) à travers un canal dispersif $`\mathbf{c}`$ (échos de la propagation), avec un bruit à 25 dB ; on reçoit $`x(n)`$. Les symboles successifs se chevauchent (interférence entre symboles) : décider $`\pm1`$ directement sur $`x(n)`$ donne beaucoup d'erreurs. Le filtre adaptatif reçoit $`x(n)`$ et doit restituer le signal émis, **retardé** : $`d(n) = s(n - \Delta)`$ (séquence d'apprentissage connue, comme en téléphonie mobile). À 5 s, le canal change. Le simulateur affiche le **taux d'erreur binaire** (TEB) sur la dernière demi-seconde, ainsi que $`|C(f)|`$ et $`|W(f)\,C(f)|`$. Le retard $`\Delta`$ est le paramètre `retard` de `REGLAGES[3]`.

- **Q9.** Lancer avec $`\Delta = 0`$, $`M = 15`$, $`\lambda = 1`$. Le filtre converge-t-il ? Pourquoi un retard est-il nécessaire ?

- **Q10.** Essayer $`\Delta = 3`$ puis $`\Delta = 7`$. Relever le TEB avant et après le changement de canal. Que montre la courbe verte $`|W(f)\,C(f)|`$ ?

- **Q11.** Régler $`\lambda`$ pour que l’égaliseur suive le changement de canal.

## Livrables

- Fichier `tp3_rls.py` complété ;

- Tableaux de Q4 et Q7 commentés ; réponses argumentées aux questions ;

- Réglages retenus pour l’égaliseur ($`M`$, $`\Delta`$, $`\lambda`$) et TEB obtenu.

> **Pour aller plus loin.** Peut-on éviter les $`M^2`$ opérations par échantillon en renonçant à l’optimalité à chaque instant ? C’est l’objet du cours 4 et du TP4 (LMS), qui reprend le scénario de l’étape 1 pour comparer les deux algorithmes. Le filtre de Kalman (jour 2) généralise le RLS : au lieu d'oublier le passé avec $`\lambda`$, il dit comment le système évolue.
