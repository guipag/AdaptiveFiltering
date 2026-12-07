# TP4 — LMS et NLMS en temps réel

> **Fiche imprimable : [`docs/pdf/TP4_LMS_temps_reel_eleve.pdf`](../pdf/TP4_LMS_temps_reel_eleve.pdf)** (mise en page UPSTI).
> Ce Markdown en est la transposition **version élève** : même contenu, sans les corrigés.

**Jour 1 · Durée : 2 h · Travail individuel**

---

## Problématique

Comment mesurer la réponse impulsionnelle d’un système que l’on ne connaît pas, **échantillon par échantillon**, dans le budget de temps d’un bloc audio ? Et que se passe-t-il quand ce système **change pendant la mesure** ? On écrit le LMS puis le NLMS dans une fonction `update()`, comme sur la Teensy, et on les confronte à des signaux simulés puis à deux mesures réelles d’un haut-parleur, dont une où le micro recule pendant l’enregistrement.

## Objectifs

- Programmer le **LMS** et le **NLMS** au fil des échantillons, avec un buffer circulaire, dans une fonction appelée par blocs ;

- Relier le pas $`\mu`$ à la vitesse de convergence, à l'erreur résiduelle et à la stabilité ($`\mu M\sigma_x^2 < 2`$) ;

- Comprendre pourquoi le NLMS est insensible au niveau de l’entrée ;

- Choisir le nombre de coefficients $`M`$ à partir de la physique du problème ;

- Distinguer **convergence** et **poursuite** pour un système variant dans le temps ; régler le compromis entre suivi et bruit ;

- Évaluer le coût de calcul d’un algorithme face au budget temps réel.

## Prérequis

- Cours 4 : descente de gradient, LMS, NLMS ;

- TP4 de temps réel (novembre) : convolution par blocs, buffer circulaire, fonction `update()` ;

- TP3 : RLS, facteur d’oubli, simulateur temps réel (tableaux de Q4 et Q5) ;

- Python : classes, tableaux `numpy`.

> **Matériel et logiciels.** Python 3 avec `numpy`, `scipy` et `matplotlib` (Anaconda convient), Spyder ou VS Code. Dans le dossier `tp_temps_reel/` : `moteur_tr.py` (le simulateur, à ne pas modifier), `tp4_lms.py` (votre fichier), `measurement_SA.wav` et `measurement_SA_mob.wav` (les mesures). Lancer `tp4_lms.py` : une fenêtre s’ouvre et l’animation démarre. Sous Spyder, le simulateur bascule tout seul l’affichage dans une fenêtre séparée.

## Le simulateur temps réel (fourni)

Comme la bibliothèque audio de la Teensy, `moteur_tr.py` découpe les signaux en blocs de $`B = 128`$ échantillons et appelle, à chaque bloc, la méthode `update()` de votre filtre, au rythme de l'horloge : un bloc toutes les $`128/F_e = 2{,}90`$ ms à 44,1 kHz. Il chronomètre chaque appel et affiche la **charge CPU**, temps passé dans `update()` divisé par la durée d’un bloc : au-delà de 100 %, le temps réel n’est plus tenu (sur la Teensy, le son craquerait).

![simulateur_tr](../images/simulateur_tr.png)

|                         |                                                                                                                                                                  |
|:------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **`update(x, d)`**      | reçoit 128 échantillons de l’entrée $`x`$ et du désiré $`d`$ ; renvoie les 128 sorties $`y(n) = \mathbf{w}^\top\mathbf{x}(n)`$ et les 128 erreurs $`e(n) = d(n) - y(n)`$ |
| **`__init__()`**        | l’équivalent de `setup()` : buffer circulaire, coefficients `self.w`, index d’écriture, gardés d’un bloc à l’autre                                               |
| **`ETAPE`, `REGLAGES`** | en bas du fichier : choix de l’étape, de $`M`$ et du pas                                                                                                           |
| **`vitesse`**           | dans `lancer()` : 1 = temps réel, 0,1 = ralenti $`\times 10`$, 0 = aussi vite que possible                                                                         |

![fenetre_etape1](../images/fenetre_etape1.png)

La fenêtre ci-dessus est celle du squelette, avant que `update()` soit écrite. **Oscilloscope** : les 10 dernières millisecondes de $`d`$, $`y`$ et $`e`$. **Courbe d'apprentissage** : l'erreur relative $`|e|^2/|d|^2`$, lissée sur 50 ms, et, quand le système est connu (simulation), l'écart $`\|\mathbf{w} - \mathbf{h}\|^2/\|\mathbf{h}\|^2`$, en dB. **Coefficients** $`\mathbf{w}`$ comparés à $`\mathbf{h}`$. **Réponse en fréquence** $`|W(f)|`$ et $`|H(f)|`$. Le simulateur ne dit pas si votre filtre fonctionne : **c’est à vous d’en juger** sur ces courbes.

> **Attention.** La charge affichée est celle de Python sur votre ordinateur, pas celle de la Teensy. Elle sert à **comparer** des algorithmes et des façons de les écrire, pas à prédire le comportement d’un processeur embarqué.

## Rappels : identification et LMS

#### Identification.

Le filtre adaptatif est placé en parallèle du système inconnu, avec la même entrée $`x(n)`$. Le désiré $`d(n)`$ est la sortie mesurée du système, bruitée. Quand l'erreur est minimale, $`\mathbf{w} \approx \mathbf{h}`$ : le filtre est un modèle du système.

![c_identification](../images/c_identification.png)

#### Descente de gradient et LMS.

Si les statistiques $`\mathbf{R}`$ et $`\mathbf{p}`$ étaient connues, on descendrait le bol $`J(\mathbf{w}) = E[e^2(n)]`$ pas à pas : $`\mathbf{w}(n+1) = \mathbf{w}(n) + \mu\,\bigl(\mathbf{p} - \mathbf{R}\,\mathbf{w}(n)\bigr)`$. Le LMS remplace $`\mathbf{R}`$ et $`\mathbf{p}`$ par leurs estimations sur un seul échantillon, $`\mathbf{x}(n)\mathbf{x}^\top(n)`$ et $`\mathbf{x}(n)\,d(n)`$ : 

```math
y(n) = \mathbf{w}^\top(n)\,\mathbf{x}(n), \qquad e(n) = d(n) - y(n), \qquad
\boxed{\mathbf{w}(n+1) = \mathbf{w}(n) + \mu\, e(n)\,\mathbf{x}(n)}
```

 avec $`\mathbf{x}(n) = [x(n), x(n-1), \dots, x(n-M+1)]^\top`$, le contenu du buffer circulaire. Coût : $`2M`$ multiplications par échantillon.

#### Choix de $`\mu`$.

La convergence en moyenne demande $`0 < \mu < 2/\lambda_{\max}`$. Comme $`\lambda_{\max} \leq \operatorname{tr}\mathbf{R} = M\sigma_x^2`$, la condition 

```math
0 < \mu\, M \sigma_x^2 < 2
```

 suffit ; en pratique on prend $`\mu`$ de l'ordre du dixième de la borne. Plus $`\mu`$ est grand, plus la convergence est rapide (pour une entrée blanche, l'écart décroît comme $`(1-\mu\sigma_x^2)^{2n}`$), mais plus les coefficients fluctuent autour de l'optimum : l'erreur résiduelle dépasse $`J_{\min}`$ d'un facteur (désajustement) d'environ $`\mu M \sigma_x^2/2`$.

## Étape 1 – LMS : identification d’un système

Le simulateur génère un bruit blanc $`x(n)`$ de variance $`\sigma_x^2 = 1`$ ($`F_e = 44{,}1`$ kHz), le fait passer dans un système $`\mathbf{h}`$ de 24 coefficients (un trajet direct et deux réflexions) et ajoute un bruit de mesure (rapport signal sur bruit de 30 dB). Au bout de 6 s, le système change brutalement. Le filtre a $`M = 32`$ coefficients.

- **Q1.** Calculer la borne sur $`\mu`$. Le pas proposé, $`\mu = 0{,}005`$, respecte-t-il la règle du dixième ? Que vaut $`\mu M \sigma_x^2`$ ?

- **Q2.** Compléter `LMS.update()` dans `tp4_lms.py` (squelette ci-dessous), lancer avec `ETAPE = 1` et vérifier sur les courbes que le filtre identifie le système. Comment le voyez-vous ?

- **Q3.** Relever l’erreur relative et l’écart $`\|\mathbf{w}-\mathbf{h}\|^2/\|\mathbf{h}\|^2`$ une fois le filtre convergé. D’où vient le plancher de l’erreur relative ?

<!-- -->

- **Q4.** Recommencer avec $`\mu = 0{,}0005`$, $`0{,}02`$ et $`0{,}05`$ (dictionnaire `REGLAGES`). Pour chaque pas, relever le temps de convergence, l'erreur relative et l'écart finaux. Interpréter avec les rappels. On peut passer en ralenti (`vitesse=0.1`) pour voir les coefficients se construire. Ce scénario est celui de l’étape 1 du TP3 : comparer au RLS ($`\lambda = 0{,}999`$ et $`0{,}99`$) la vitesse de convergence, l’écart final et le temps de suivi après le changement à 6 s.

- **Q5.** Écrire la lecture du buffer de deux façons : avec une boucle `for k in range(self.M)`, comme en C, puis avec l’indexation `numpy`. Comparer la charge CPU pour $`M = 32`$ puis $`M = 128`$ (en divisant $`\mu`$ par 4). Conclure sur le coût de l’interpréteur Python. Comparer à la charge du RLS relevée au TP3 et au nombre de multiplications par échantillon des deux algorithmes.

| $`\mu`$  | $`\mu M\sigma_x^2`$ | temps de convergence | erreur relative | écart $`\|\mathbf{w}-\mathbf{h}\|^2/\|\mathbf{h}\|^2`$ |
|:-------|:-----------------:|:--------------------:|:---------------:|:----------------------------------------------------:|
| 0,0005 |                   |                      |                 |                                                      |
| 0,005  |                   |                      |                 |                                                      |
| 0,02   |                   |                      |                 |                                                      |
| 0,05   |                   |                      |                 |                                                      |

## Étape 2 – LMS : le niveau de l’entrée change

Même système, mais à $`t = 4`$ s le niveau de l'entrée est multiplié par 4 ; à 8 s, le système change. On garde $`\mu = 0{,}005`$.

- **Q6.** Avant de lancer : que devient $`\mu M\sigma_x^2`$ après $`t = 4`$ s ? Que prévoyez-vous ?

- **Q7.** Lancer avec `ETAPE = 2`. Décrire ce qui se passe. Quel pas faudrait-il pour survivre au saut ? Le vérifier. Que perd-on ?

## Étape 3 – NLMS : un pas indépendant du niveau

Le terme de mise à jour $`\mu\,e(n)\,\mathbf{x}(n)`$ est proportionnel deux fois au niveau de l'entrée (par $`\mathbf{x}`$ et par $`e`$). Le **NLMS** divise le pas par la puissance du vecteur d’entrée : 

```math
\boxed{\mathbf{w}(n+1) = \mathbf{w}(n) + \frac{\tilde\mu}{\varepsilon + \|\mathbf{x}(n)\|^2}\,e(n)\,\mathbf{x}(n)},
\qquad 0 < \tilde\mu < 2,
```

 où $`\varepsilon`$ évite la division par zéro dans les silences. Le réglage de $`\tilde\mu`$ (`mu` dans `REGLAGES`) ne dépend plus du niveau. En temps réel, $`\|\mathbf{x}(n)\|^2`$ se met à jour en $`O(1)`$ : une case entre, une case sort, 

```math
\|\mathbf{x}(n)\|^2 = \|\mathbf{x}(n-1)\|^2 + x^2(n) - x^2(n-M).
```

- **Q8.** Compléter `NLMS.update()` (en recalculant d’abord $`\|\mathbf{x}(n)\|^2`$ à chaque échantillon) et lancer avec `ETAPE = 3` ($`\tilde\mu = 0{,}1`$). Comparer à l’étape 2.

- **Q9.** Relever l’écart avant le saut de niveau et juste avant le changement de système. Pourquoi est-il *meilleur* après le saut ?

- **Q10.** Bonus : remplacer le calcul de $`\|\mathbf{x}(n)\|^2`$ par la puissance glissante `self.p`. Attention à l'ordre : où se trouve $`x(n-M)`$ au moment où l'on écrit $`x(n)`$ ? Les résultats doivent être identiques.

## Étape 4 – Mesure réelle : réponse d’un haut-parleur

La réponse d’un haut-parleur a été mesurée en salle semi-anéchoïque : le microphone (Brüel & Kjær 4958) est posé au sol, à 1 m du haut-parleur, pour éviter les réflexions. L’excitation est un bruit blanc ; acquisition à 44,1 kHz. Dans `measurement_SA.wav`, la première colonne est l’entrée $`x(n)`$ (le signal envoyé au haut-parleur), la seconde le désiré $`d(n)`$ (le microphone). Le système n'est plus connu : l'écart $`\|\mathbf{w}-\mathbf{h}\|^2`$ n’est plus affiché, seule reste l’erreur relative. Les coefficients sont comparés à une estimation hors ligne (intercorrélation sur tout l’enregistrement).

- **Q11.** Lancer `ETAPE = 4` avec le réglage proposé ($`M = 128`$). Que constatez-vous ? Calculer le retard de propagation entre le haut-parleur et le micro, en échantillons ($`c = 343`$ m/s). Conclure.

- **Q12.** Remplir le tableau pour $`M = 256`$, 512 et 1024 ($`\tilde\mu = 0{,}1`$). Quelle durée de réponse impulsionnelle couvre-t-on avec $`M = 1024`$ ?

- **Q13.** Pour $`M = 1024`$ : lire la distance indiquée sous les coefficients, comparer la réponse en fréquence à l’estimation hors ligne et commenter la réponse du haut-parleur (basses, aigus). Qu’est-ce qui limite l’erreur résiduelle ?

| $`M`$                    | 128 | 256 | 512 | 1024 |
|:-----------------------|:---:|:---:|:---:|:----:|
| durée couverte (ms)    |     |     |     |      |
| erreur résiduelle (dB) |     |     |     |      |
| charge CPU (%)         |     |     |     |      |

## Étape 5 – Un système variant dans le temps

#### Deux sortes de non-stationnarité.

Les filtres adaptatifs, parce qu’ils se mettent à jour à chaque échantillon, permettent de travailler hors du cadre stationnaire. Deux situations se présentent, éventuellement en même temps :

- les **signaux** ont des propriétés statistiques qui varient (étapes 2 et 3) : l’optimum $`\mathbf{w}_o`$ ne bouge pas, l’algorithme ne doit pas être perturbé ;

- le **système** varie (changement brutal des étapes 1 à 3, ou continu ici) : l’optimum $`\mathbf{w}_o(n)`$ bouge, le filtre doit le **suivre**.

On note $`w(m,n)`$ le coefficient $`m`$ du filtre valable à l'instant $`n`$, et $`h(m,n)`$ la réponse impulsionnelle du système à l'instant $`n`$.

#### Convergence et poursuite.

Tout filtre adaptatif part de valeurs fausses et met un certain temps à atteindre l’optimum : c’est la **convergence**, un régime transitoire. Suivre un système qui change est un phénomène de **régime permanent** : la **poursuite**. L’erreur en excès a alors deux origines : le bruit sur les coefficients, qui croît avec le pas, et le retard du filtre sur le système, qui décroît avec le pas et croît avec la vitesse de variation. Le meilleur pas dépend donc de la vitesse à laquelle le système change.

#### La mesure.

Même dispositif qu’à l’étape 4, mais le microphone a été **reculé pendant l’enregistrement** : c’est l’équivalent d’une réponse de salle qui évolue (on se déplace, la température change, on bouge un meuble…). Fichier `measurement_SA_mob.wav`, 20 s à $`F_e = 51{,}2`$ kHz : colonne 1 = signal envoyé au haut-parleur $`x(n)`$, colonne 2 = microphone $`d(n)`$.

- **Q14.** Lancer `ETAPE = 5` ($`M = 512`$, $`\tilde\mu = 0{,}05`$). Pourquoi $`M = 512`$ ? Observer les coefficients et la courbe d’apprentissage : pendant le recul, le filtre suit-il ?

- **Q15.** Remplir le tableau (erreur relative lue sur la courbe d’apprentissage). Quel pas choisiriez-vous ? Justifier par le compromis entre convergence, poursuite et bruit.

- **Q16.** À l’aide de la distance affichée sous les coefficients, estimer les positions de départ et d’arrivée du micro et sa vitesse moyenne de recul.

- **Q17.** Modifier `update()` (ou écrire une boucle à part sur `moteur_tr.scenario(5, ...)`) pour enregistrer $`w(m,n)`$ toutes les 50 ms et tracer la carte $`w(m,n)`$ en fonction de $`m`$ et de $`n`$. Analyser la réponse au milieu du déplacement. Qu’observe-t-on en plus du trajet direct ?

| $`\tilde\mu`$ | micro immobile (0,5 – 2,5 s) | pendant le recul (5 – 15 s) | micro immobile (18 – 20 s) |
|:------------|:----------------------------:|:---------------------------:|:--------------------------:|
| 0,05        |                              |                             |                            |
| 0,2         |                              |                             |                            |
| 0,5         |                              |                             |                            |
| 1           |                              |                             |                            |

## Livrables

- Fichier `tp4_lms.py` complété (LMS, NLMS, puissance glissante) ;

- Tableaux de Q4, Q12 et Q15 commentés ; réponses argumentées aux questions ;

- Carte $`w(m,n)`$ de Q17 et son analyse.

> **Pour aller plus loin.** Comparer au **RLS** du TP3 sur la mesure de l’étape 5 : convergence plus rapide, mais coût en $`M^2`$, intenable pour $`M = 512`$ en temps réel. Le filtre de Kalman (jour 2) va plus loin : au lieu d’oublier le passé sans savoir comment le système bouge, il *modélise* cette évolution.
