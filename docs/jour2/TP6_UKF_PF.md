# TP6 — UKF et filtre particulaire

> **Fiche imprimable : [`docs/pdf/TP6_UKF_PF_temps_reel_eleve.pdf`](../pdf/TP6_UKF_PF_temps_reel_eleve.pdf)** (mise en page UPSTI).
> Ce Markdown en est la transposition **version élève** : même contenu, sans les corrigés.

**Jour 2 (après-midi, ouverture) · Durée : 1 h · Code fourni**

---

## Problématique

Le Kalman étendu linéarise le modèle autour de l’estimation et suppose des bruits gaussiens. Peut-on se passer des dérivées ? Et que faire quand le capteur envoie de temps en temps des **mesures aberrantes** ? On reprend le pendule du TP5 avec deux réponses du cours : le filtre de Kalman « unscented » (UKF), qui fait passer quelques points bien choisis dans le vrai modèle, et le **filtre particulaire**, qui représente toute la densité par un nuage de particules, que l’on voit évoluer en temps réel. Le code est **fourni et fonctionne** : on joue sur les réglages, on observe, on explique.

## Objectifs

- Relier chaque ligne d’un UKF (points sigma, moyennes et covariances pondérées, correction) et d’un filtre particulaire (prédiction, pondération, estimation, rééchantillonnage) aux équations du cours ;

- Observer l’effet des réglages : $`\alpha`$, $`\beta`$, $`\kappa`$ pour l’UKF ; nombre de particules, rééchantillonnage et bruit d’état pour le filtre particulaire ;

- Comprendre la dégénérescence, le nombre effectif de particules et l’appauvrissement ;

- Exploiter la liberté du filtre particulaire sur la vraisemblance (bruit non gaussien) ;

- Évaluer le coût de chaque filtre face au budget temps réel.

## Prérequis

- Cours « Au-delà de Kalman » (ouverture) : UKF et filtre particulaire ;

- TP5 : le pendule, le simulateur `moteur_etat.py`, l’EKF.

> **Matériel et logiciels.** Dans le dossier `tp_temps_reel/` : `moteur_etat.py` et `moteur_tr.py` (à ne pas modifier), `tp6_ukf_pf.py` (code complet : on ne modifie que `ETAPE` et `REGLAGES`, dont les clés sont décrites en commentaire). Le simulateur est celui du TP5 ; pour le filtre particulaire, il dessine aussi le nuage `self.particules` sur le pendule et trace le nombre effectif de particules `self.neff`. L’EKF du TP5 est fourni (classe `EKF`) : ajouter `classe='EKF'` dans `REGLAGES` pour rejouer une étape avec lui (les réglages propres aux autres filtres sont alors ignorés).

## Rappels

#### Moyennes et covariances suffisent.

La correction de Kalman s’écrit avec la mesure prédite $`\hat d`$, sa variance $`S`$ et la covariance croisée $`\mathbf{P}_{wd}`$ entre l’état et la mesure : 

```math
\mathbf{k} = \frac{\mathbf{P}_{wd}}{S},\qquad
\hat{\mathbf{w}}(n) = \hat{\mathbf{w}}(n|n-1) + \mathbf{k}\,\bigl(d(n) - \hat d(n)\bigr),\qquad
\mathbf{P}(n) = \mathbf{P}(n|n-1) - S\,\mathbf{k}\,\mathbf{k}^\top.
```

 EKF, UKF et filtre particulaire ne diffèrent que par la façon d’obtenir ces moments après les non-linéarités $`\mathbf{f}`$ (état) et $`g`$ (mesure, ici $`g(\mathbf{w}) = \frac{180}{\pi}\theta`$).

#### UKF.

$`2M+1`$ points sigma ($`M = 2`$) ont exactement la moyenne $`\hat{\mathbf{w}}`$ et la covariance $`\mathbf{P}`$ : 

```math
\boldsymbol{\chi}_0 = \hat{\mathbf{w}},\quad
\boldsymbol{\chi}_i = \hat{\mathbf{w}} + \sqrt{c}\,\mathbf{L}_i,\quad
\boldsymbol{\chi}_{M+i} = \hat{\mathbf{w}} - \sqrt{c}\,\mathbf{L}_i,\qquad
\mathbf{P} = \mathbf{L}\mathbf{L}^\top,\quad c = \alpha^2(M+\kappa),
```

 avec les poids $`W_0^{(m)} = 1 - M/c`$, $`W_0^{(c)} = W_0^{(m)} + 1 - \alpha^2 + \beta`$, $`W_i^{(m)} = W_i^{(c)} = 1/(2c)`$. On les fait passer dans $`\mathbf{f}`$ pour prédire (on ajoute $`\mathbf{Q}`$), puis de nouveaux points dans $`g`$ pour corriger (on ajoute $`R_v`$).

![ukf_flux](../images/ukf_flux.png)

#### Filtre particulaire.

La densité de l’état est représentée par $`N_p`$ particules $`\mathbf{w}^{(i)}`$ de poids $`\rho_i`$. À chaque mesure : **prédire** $`\mathbf{w}^{(i)} \leftarrow \mathbf{f}(\mathbf{w}^{(i)}) + \mathbf{q}^{(i)}`$ (tirage selon $`\mathbf{Q}`$) ; **peser** $`\rho_i \propto \rho_i\,p\bigl(d(n)\,|\,\mathbf{w}^{(i)}\bigr)`$, normalisés ; **estimer** $`\hat{\mathbf{w}} = \sum_i \rho_i\mathbf{w}^{(i)}`$ ; **rééchantillonner** quand le nombre effectif $`N_{\text{eff}} = 1/\sum_i\rho_i^2`$ passe sous $`N_p/2`$. Pour éviter que tous les poids soient arrondis à zéro, on calcule les log-vraisemblances et l’on retranche leur maximum avant l’exponentielle.

![pf_principe](../images/pf_principe.png)

![reech_systematique](../images/reech_systematique.png)

## Étape 1 – UKF

Pendule lâché à 90°, $`\sigma_v = 42{,}1`$°, comme à l’étape 3 du TP5.

- **Q1.** Lancer `ETAPE = 1`. Dans `UKF.update()`, repérer les trois temps du rappel : points sigma passés dans $`\mathbf{f}`$, nouveaux points passés dans $`g`$, correction. Quelle opération remplace la jacobienne de l’EKF ?

- **Q2.** Comparer à l’EKF (`classe='EKF'`) : erreurs RMS, temps de calcul. Pourquoi les deux filtres font-ils presque aussi bien ici ?

- **Q3.** Essayer $`\alpha = 0{,}1`$, puis $`(\alpha, \beta, \kappa) = (1, 0, 1)`$ (clés `alpha`, `beta`, `kappa`). Conclure. Quel est l’avantage pratique de l’UKF ?

## Étape 2 – Filtre particulaire

- **Q4.** Lancer `ETAPE = 2` ($`N_p = 1000`$). Dans `FiltreParticulaire.update()`, repérer les quatre étapes : prédire, peser, estimer, rééchantillonner. Observer le nuage sur le pendule et $`N_{\text{eff}}`$.

- **Q5.** Remplir le tableau pour $`N_p = 30`$, 100, 1000 et 5000.

- **Q6.** Supprimer le rééchantillonnage (`seuil=0`). Que se passe-t-il ?

- **Q7.** Revenir au rééchantillonnage et diviser $`\mathbf{Q}`$ par 100. Que se passe-t-il ? Pourquoi ?

- **Q8.** Le filtre particulaire pourrait-il tourner à 44,1 kHz ?

| $`N_p`$            | 30  | 100 | 1000 | 5000 |
|:-----------------|:---:|:---:|:----:|:----:|
| erreur RMS angle |     |     |      |      |
| temps par mesure |     |     |      |      |

## Étape 3 – Des mesures aberrantes

Le capteur est maintenant précis (écart-type 5°), mais 5 % des mesures sont aberrantes (écart-type 80°) : le bruit est un **mélange** de deux gaussiennes, 

```math
p(v) = (1-\varepsilon)\,\mathcal{N}(0, \sigma_1^2) + \varepsilon\,\mathcal{N}(0, \sigma_2^2),
\qquad \varepsilon = 0{,}05,\ \sigma_1 = 5°,\ \sigma_2 = 80°.
```

- **Q9.** Lancer `ETAPE = 3` avec la vraisemblance gaussienne ($`R_v = 25`$). Observer l'effet des aberrations. Comparer à l'EKF avec $`R_v = 25`$, puis avec $`R_v = 0{,}95\times 25 + 0{,}05\times 6400 \approx 344`$ (la variance totale du mélange).

- **Q10.** Passer à la vraisemblance en mélange (`melange=True`) et expliquer le résultat. À quoi sert `np.logaddexp` dans la méthode `log_vraisemblance()` ?

## Livrables

- Réglages essayés et observations ; tableau de Q5 ;

- Comparaison EKF, UKF, filtre particulaire sur les étapes 1 et 3 (erreur, coût).

![pf_boucle](../images/pf_boucle.png)
