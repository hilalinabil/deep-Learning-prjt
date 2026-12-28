# Rapport scientifique — Projet de fin de module : Deep Learning

**EMSI Casablanca · Filière Informatique · Année universitaire 2026–2027**  
**Intitulé** : Conception, implémentation, comparaison et analyse critique de modèles de deep learning pour données tabulaires, images et séquences.

---

## Table des matières

1. [Introduction générale et problématique](#1-introduction-générale-et-problématique)
2. [Méthodologie expérimentale et reproductibilité](#2-méthodologie-expérimentale-et-reproductibilité)
3. [Partie I — MLP et ingénierie PyTorch (Adult Income)](#3-partie-i--mlp-et-ingénierie-pytorch-adult-income)
4. [Partie II — CNN et vision par ordinateur (Fashion-MNIST)](#4-partie-ii--cnn-et-vision-par-ordinateur-fashion-mnist)
5. [Partie III — Modèles séquentiels : RNN, LSTM, GRU et Seq2Seq (Tatoeba fra-eng)](#5-partie-iii--modèles-séquentiels--rnn-lstm-gru-et-seq2seq-tatoeba-fra-eng)
6. [Question transversale finale](#6-question-transversale-finale)
7. [Limites, perspectives et conclusion](#7-limites-perspectives-et-conclusion)
8. [Annexe expérimentale](#8-annexe-expérimentale)

---

## 1. Introduction générale et problématique

L'apprentissage profond repose sur un paradigme commun : l'optimisation par descente de gradient stochastique d'une fonction de perte différentiable sur une composition paramétrée de transformations non linéaires. Pourtant, une architecture unique ne suffit pas à traiter efficacement toutes les modalités. Ce projet répond à la problématique suivante :

> **Comment le deep learning adapte-t-il ses architectures à la structure des données — tabulaire, image et séquentielle — et pourquoi un même paradigme d'apprentissage supervisé doit-il être décliné différemment selon la géométrie, la dépendance locale, la temporalité et la représentation des données ?**

Pour y répondre de façon rigoureuse, trois cadres complémentaires sont implémentés sous PyTorch, évalués sur des jeux de données réels et accompagnés d'ablations contrôlées :

| Partie | Modalité | Jeu de données | Architectures | Métrique principale (test) | Meilleur résultat (test) |
|---|---|---|---|---|---|
| I | Tabulaire | Adult Income (48 842 lignes) | MLP (`nn.Sequential` / classe), baselines | F1-score binaire | **0,6776** (`part1_mlp_init_xavier`) |
| II | Images | Fashion-MNIST (70 000 images) | LeNet, CNN + ablations, MLP | Accuracy multi-classe | **0,9023** (`part2_ablation_avgpool`) |
| III (LM) | Séquences | Tatoeba `fra-eng` (25 000 paires) | Bigramme, RNN, LSTM, GRU | Perplexité (PPL) | **22,26** (`part3_lm_lstm`) |
| III (Trad.) | Séquences | Tatoeba `fra-eng` (français → anglais) | Seq2Seq GRU + décodage | BLEU-4 (corpus) | **0,2556** (`part4_seq2seq_gru`, beam `k=5, α=0.6`) |

---

## 2. Méthodologie expérimentale et reproductibilité

L'architecture logicielle impose une séparation unidirectionnelle stricte :

```
configuration (YAML) → données → modèles (nn.Module) → entraînement (Trainer) → évaluation & figures
```

Les principes méthodologiques appliqués uniformément à l'ensemble du projet sont les suivants :

1. **Reproductibilité déterministe** : graine fixée à `42` pour `random`, `PYTHONHASHSEED`, NumPy et PyTorch (options cuDNN déterministes activées).
2. **Environnement matériel vérifié** : PyTorch `2.6.0+cu124` sur GPU `NVIDIA GeForce RTX 3050 Laptop GPU` (3 897,5 Mio de VRAM), avec vérification explicite de cohérence de périphérique entre modèle et tenseurs (`assert_same_device`).
3. **Absence de fuite de données (*data leakage*)** :
   - Partie I : imputation, standardisation (`StandardScaler`) et encodage (`OneHotEncoder`) ajustés exclusivement sur `train`.
   - Partie II : moyenne et écart-type de normalisation calculés uniquement sur `train`.
   - Partie III : déduplication stricte sur la phrase française source avant le découpage `train/val/test` (zéro phrase source partagée entre splits) et vocabulaires construits uniquement sur `train`.
4. **Protocole de sélection** : tous les choix de modèles, d'initialisations, d'ablations et d'hyperparamètres de décodage sont effectués sur l'ensemble de **validation** ; l'ensemble de **test** est réservé à l'évaluation finale.
5. **Traçabilité** : chaque expérience enregistre sa configuration (`config.yaml`), son historique par époque (`metrics.csv`), son meilleur `state_dict` (`best_model.pt`), son résumé (`summary.json`), son temps d'entraînement et son nombre de paramètres dans `outputs/`.

---

## 3. Partie I — MLP et ingénierie PyTorch (Adult Income)

### 3.1 Fondements théoriques

Un perceptron multi-couche (MLP) compose des transformations affines et des activations non linéaires :
$$\mathbf{h}^{(\ell)} = \phi\!\left(\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)} + \mathbf{b}^{(\ell)}\right), \qquad \hat{\mathbf{y}} = \mathbf{W}^{(L)}\mathbf{h}^{(L-1)} + \mathbf{b}^{(L)}.$$

Sous PyTorch, toute architecture hérite de `nn.Module`, qui recense automatiquement les paramètres (`nn.Parameter`) soumis à la différentiation automatique (*autograd*). La rétropropagation calcule $\nabla_\theta \mathcal{L}$ en appliquant la règle de dérivation en chaîne de la sortie vers l'entrée. L'état sérialisable `state_dict()` stocke les tenseurs de paramètres indépendamment du code de la classe, ce qui facilite la sauvegarde et le rechargement sur CPU ou GPU.

L'**initialisation des poids** conditionne la brisure de symétrie et la préservation de la variance des activations et des gradients. Une initialisation constante produit des neurones strictement identiques dont les mises à jour restent identiques à chaque itération. À l'inverse, l'initialisation de **Xavier/Glorot** choisit une variance proportionnelle à $2 / (n_{\text{in}} + n_{\text{out}})$ afin d'éviter la saturation ou l'effondrement des signaux.

### 3.2 Préparation des données

Le jeu **Adult Income** compte **48 842** individus et **14** attributs bruts (**6** numériques : `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week` ; **8** catégoriels : `workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`). Avant imputation, trois colonnes comportent des valeurs manquantes : `workclass` (2 799), `occupation` (2 809) et `native-country` (857). Après imputation (0 valeur manquante restante), standardisation et encodage one-hot, la dimension d'entrée atteint **105** caractéristiques.

Le découpage stratifié `70 % / 15 % / 15 %` préserve un déséquilibre de classe stable (~23,93 % de revenus `>50K`) :

| Split | Classe 0 (`<=50K`) | Classe 1 (`>50K`) | Total | Taux classe positive |
|---|---:|---:|---:|---:|
| Train | 26 008 | 8 181 | 34 189 | 23,93 % |
| Validation | 5 573 | 1 753 | 7 326 | 23,93 % |
| Test | 5 574 | 1 753 | 7 327 | 23,93 % |

### 3.3 Implémentation, inspection des paramètres et sauvegarde

Deux implémentations strictement équivalentes d'architecture `105 → 128 → 64 → 2` (**21 954** paramètres entraînables) ont été réalisées : une version `nn.Sequential` et une classe personnalisée héritant de `nn.Module`. À poids identiques, l'écart maximal absolu entre les logits produits vaut **`0,0`** (`sequential_vs_custom_outputs_equal = true`).

L'inspection via `named_parameters()` (`outputs/tables/part1_mlp/named_parameters_custom_mlp.csv`) confirme la répartition exacte des paramètres :

| Nom du paramètre | Forme | Nombre de scalaires | Dtype | `requires_grad` |
|---|---|---:|---|---|
| `hidden_layers.0.weight` | `[128, 105]` | 13 440 | `float32` | `True` |
| `hidden_layers.0.bias` | `[128]` | 128 | `float32` | `True` |
| `hidden_layers.1.weight` | `[64, 128]` | 8 192 | `float32` | `True` |
| `hidden_layers.1.bias` | `[64]` | 64 | `float32` | `True` |
| `output.weight` | `[2, 64]` | 128 | `float32` | `True` |
| `output.bias` | `[2]` | 2 | `float32` | `True` |

Le rechargement du meilleur `state_dict` (`outputs/checkpoints/part1_mlp_init_xavier/best_model.pt`) sur `cuda:0` donne des logits **strictement égaux bit à bit** (`max_abs_logit_diff = 0.0`, `logits_bitwise_equal = true` sur un lot sonde de 64 exemples).

### 3.4 Résultats expérimentaux

#### Diagnostic de symétrie à l'étape 0 (`outputs/tables/part1_mlp/symmetry_diagnostic.csv`)

| Stratégie | Perte étape 0 | Écart max lignes poids | Écart max lignes gradient | Norme gradient `fc1` |
|---|---:|---:|---:|---:|
| `normal` | 0,6931 | 0,0516 | 0,00025 | 0,00228 |
| `constant` | 0,6931 | **0,0000** | **0,00000** | **0,00000** |
| `xavier` | 0,7272 | 0,3166 | 0,06310 | 0,54590 |

La stratégie constante annule tout gradient et toute différentiation entre neurones de `fc1` à l'étape 0 : c'est la preuve expérimentale directe du problème de symétrie.

#### Comparaison des initialisations et architectures sur validation (`outputs/tables/part1_mlp/init_and_arch_comparison.csv`)

| Expérience | Architecture | Init. | Meilleure époque / total | `val_loss` | `val_acc` | `val_precision` | `val_recall` | `val_f1` | Temps (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `part1_mlp_init_normal` | custom | `normal` | 15 / 21 | 0,3000 | 0,8639 | 0,7554 | 0,6378 | 0,6916 | 13,89 |
| `part1_mlp_init_constant` | custom | `constant` | 30 / 30 | 0,3460 | 0,8533 | 0,7127 | 0,6480 | 0,6788 | 19,11 |
| **`part1_mlp_init_xavier`** | custom | **`xavier`** | **13 / 19** | **0,2996** | **0,8658** | **0,7584** | 0,6446 | **0,6969** | 10,67 |
| `part1_mlp_sequential` | sequential | `xavier` | 9 / 15 | 0,2993 | 0,8640 | 0,7502 | 0,6475 | 0,6950 | 8,15 |

![Comparaison des initialisations](../outputs/figures/part1_mlp/init_comparison_curves.png)

#### Comparaison finale face aux références sur validation et test (`outputs/tables/part1_mlp/baselines_vs_best_mlp.csv`)

| Modèle | Paramètres | `val_acc` | `val_f1` | `test_acc` | `test_precision` | `test_recall` | `test_f1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classe majoritaire | 0 | 0,7607 | 0,0000 | 0,7607 | 0,0000 | 0,0000 | 0,0000 |
| Régression logistique | 106 | 0,8560 | 0,6671 | 0,8515 | **0,7411** | 0,5830 | 0,6526 |
| **Meilleur MLP (`xavier`)** | 21 954 | **0,8658** | **0,6969** | **0,8574** | 0,7379 | **0,6264** | **0,6776** |

Sur le test, la matrice de confusion du meilleur MLP est : `TN = 5 184`, `FP = 390`, `FN = 655`, `TP = 1 098`.

![Matrice de confusion test MLP](../outputs/figures/part1_mlp/best_mlp_confusion_matrix_test.png)

### 3.5 Analyse critique et question de synthèse — Partie I

> **Question de synthèse – Partie I** : *Dans quelle mesure un MLP bien paramétré constitue-t-il une solution pertinente pour la classification tabulaire sur un dataset réel, et quelles sont ses principales limites au regard de la structure statistique des données étudiées ?*

Sur **Adult Income**, un MLP bien initialisé (`xavier`) dépasse nettement la référence triviale (+0,6776 en F1) et améliore la régression logistique de **+0,59 point d'accuracy** (`0,8515 → 0,8574`) et **+2,50 points de F1** (`0,6526 → 0,6776`), principalement grâce à un gain de **+4,34 points de rappel** (`0,5830 → 0,6264`) tout en préservant une précision comparable (`0,7379` contre `0,7411`). Cela démontre que des interactions non linéaires entre attributs (âge, niveau d'éducation, statut marital, gains en capital, heures travaillées) apportent un signal réel.

Toutefois, cette pertinence reste **nuancée** face à la structure des données tabulaires :
1. **Absence d'invariance naturelle et coût paramétrique** : passer de `106` paramètres (régression logistique) à `21 954` paramètres (`×207`) ne procure qu'un gain modeste de +0,59 point d'accuracy.
2. **Déséquilibre de classes et erreurs résiduelles** : 655 individus `>50K` restent mal classés (faux négatifs), illustrant que l'accuracy brute (`85,74 %`) masque une sensibilité perfectible. Une pondération de perte ou un ajustement du seuil de décision serait pertinent selon le coût métier.
3. **Sensibilité au prétraitement et à l'optimisation** : l'encodage one-hot rend l'entrée creuse et anisotrope, rendant le MLP sensible à la standardisation et à l'initialisation (avec `constant`, la perte reste à `0,3460` après 30 époques contre `0,2996` à l'époque 13 avec `xavier`).
4. **Compétition avec les modèles à arbres** : sur données tabulaires hétérogènes, les méthodes de *gradient boosting* (XGBoost, LightGBM, CatBoost) capturent naturellement des frontières orthogonales aux axes sans nécessiter de standardisation ni d'encodage dense. Un MLP est donc pertinent comme solution neuronale solide et extensible (multi-modalité, apprentissage continu), mais rarement optimal par défaut sur petit/moyen tableau hétérogène.

---

## 4. Partie II — CNN et vision par ordinateur (Fashion-MNIST)

### 4.1 Fondements théoriques et calculs dimensionnels

Un MLP qui aplatit une image perd immédiatement son organisation bidimensionnelle et doit réapprendre séparément chaque motif à chaque position (explosion paramétrique et absence d'équivariance par translation). Les CNN exploitent trois biais inductifs majeurs :
- la **localité** (champ récepteur restreint),
- le **partage des poids** (un même filtre balaie toute l'image),
- la **hiérarchie des représentations** (bords/textures en couche basse, silhouettes/classes en couche haute).

Pour une entrée de taille $(H, W)$, un noyau $(k_h, k_w)$, un padding $(p_h, p_w)$ et un stride $(s_h, s_w)$, la taille de sortie vaut :
$$H_{\text{out}} = \left\lfloor \frac{H - k_h + 2p_h}{s_h} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W - k_w + 2p_w}{s_w} \right\rfloor + 1.$$

Une convolution $1 \times 1$ agit comme un MLP appliqué pixel par pixel à travers les canaux, mélangeant l'information inter-canaux sans altérer les dimensions spatiales.

### 4.2 Implémentations manuelles vs PyTorch

Les opérateurs de corrélation croisée 2D (simple et multi-canaux), convolution $1 \times 1$, max-pooling et average-pooling ont été programmés manuellement dans `src/part2_cnn/ops.py` et comparés aux couches PyTorch correspondantes (`outputs/tables/part2_cnn/manual_ops_verification.csv`) :

| Opération | Forme de sortie | Écart absolu max | Concordance |
|---|---|---:|---|
| `corr2d (p=1, s=2)` | `[5, 6]` | `4,77 × 10⁻⁷` | `True` |
| `corr2d_multi_in_out (3→4, 3×3)` | `[4, 9, 9]` | `2,38 × 10⁻⁶` | `True` |
| `corr2d_multi_in_out_1x1 (3→5)` | `[5, 9, 9]` | `0,0` | `True` |
| `max_pool2d (2×2, s=2)` | `[4, 4]` | `0,0` | `True` |
| `avg_pool2d (2×2, s=2)` | `[4, 4]` | `2,98 × 10⁻⁸` | `True` |

Tous les écarts sont de l'ordre de la précision flottante `float32`, validant intégralement les implémentations manuelles.

### 4.3 Données Fashion-MNIST et architecture LeNet

Le corpus **Fashion-MNIST** comprend **70 000** images en niveaux de gris ($1 \times 28 \times 28$) réparties de manière strictement équilibrée sur 10 classes : **50 000** en apprentissage (5 000/classe), **10 000** en validation (1 000/classe) et **10 000** en test (1 000/classe). La normalisation utilise les statistiques du seul `train` : moyenne `0,2863`, écart-type `0,3532`.

La trace dimensionnelle de l'architecture LeNet de base (`outputs/tables/part2_cnn/lenet_shapes.csv`) est :

| Couche | Sortie | Rôle |
|---|---|---|
| `Conv2d(1→6, k=5, p=2)` + `Sigmoid`/`ReLU` | `[1, 6, 28, 28]` | Extraction des motifs élémentaires |
| `Pool2d(k=2, s=2)` | `[1, 6, 14, 14]` | Sous-échantillonnage spatial |
| `Conv2d(6→16, k=5, p=0)` + `Sigmoid`/`ReLU` | `[1, 16, 10, 10]` | Combinaison spatiale de motifs |
| `Pool2d(k=2, s=2)` | `[1, 16, 5, 5]` | Compression spatiale avant classification |
| `Flatten` → `Linear(400→120→84→10)` | `[1, 10]` | Tête de classification |

### 4.4 Résultats expérimentaux et étude d'ablation

#### Ablation facteur par facteur sur validation (`outputs/tables/part2_cnn/ablation_study.csv`)

| Expérience | Facteur étudié | Meilleure époque / total | `val_loss` | `val_acc` | `val_f1_macro` | Paramètres | Temps (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `part2_cnn_ref` | Référence (ReLU + MaxPool) | 7 / 11 | 0,2841 | 0,8999 | 0,9004 | 61 706 | 17,21 |
| `part2_ablation_no_padding` | Padding (`p1=0` vs `p1=2`) | 10 / 14 | 0,2943 | 0,8971 | 0,8962 | 44 426 | 25,90 |
| `part2_ablation_stride2` | Stride (`s1=2` vs `s1=1`) | 15 / 15 | 0,3663 | 0,8672 | 0,8647 | 15 626 | 16,80 |
| **`part2_ablation_avgpool`** | **Pooling (Avg vs Max)** | **10 / 14** | **0,2543** | **0,9117** | **0,9119** | **61 706** | 22,05 |
| `part2_ablation_more_filters` | Filtres (`12/32` vs `6/16`) | 9 / 13 | 0,2558 | 0,9107 | 0,9112 | 117 078 | 24,61 |
| `part2_ablation_1x1_conv` | Conv `1×1` (avec vs sans) | 9 / 13 | 0,2637 | 0,9096 | 0,9091 | 61 978 | 27,99 |

![Comparaison des ablations CNN](../outputs/figures/part2_cnn/ablation_comparison.png)

#### Comparaison finale sur le jeu de test (`outputs/tables/part2_cnn/final_test_comparison.csv`)

| Modèle | `val_acc` | `test_acc` | `test_precision_macro` | `test_recall_macro` | `test_f1_macro` | Paramètres | Temps (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `part2_lenet_baseline` (Sigmoid + AvgPool) | 0,8790 | 0,8609 | 0,8631 | 0,8609 | 0,8614 | 61 706 | 23,45 |
| `part2_cnn_ref` (ReLU + MaxPool) | 0,8999 | 0,8898 | 0,8920 | 0,8898 | 0,8905 | 61 706 | 17,21 |
| **`part2_ablation_avgpool` (ReLU + AvgPool)** | **0,9117** | **0,9023** | **0,9037** | **0,9023** | **0,9025** | **61 706** | 22,05 |
| `part2_mlp_fashion` (MLP aplati) | 0,8978 | 0,8851 | 0,8850 | 0,8851 | 0,8848 | 235 146 | 14,72 |

![Cartes de caractéristiques](../outputs/figures/part2_cnn/feature_maps_conv1_conv2.png)

### 4.5 Analyse critique et question de synthèse — Partie II

> **Question de synthèse – Partie II** : *Pourquoi un CNN est-il plus pertinent qu'un MLP pour une tâche de classification d'images sur un dataset réel, et comment les choix de padding, stride, pooling et profondeur influencent-ils réellement les performances du modèle ?*

Sur Fashion-MNIST, le meilleur CNN (`part2_ablation_avgpool`) surclasse le MLP de **+1,72 point d'accuracy test** (`0,9023` contre `0,8851`) tout en mobilisant **3,81 fois moins de paramètres** (`61 706` contre `235 146`). L'efficacité statistique provient directement du partage des poids et de la localité : les cartes de caractéristiques de `conv1` détectent les contours et orientations élémentaires (emmanchures, semelles, cols), tandis que celles de `conv2` composent des motifs plus abstraits qui restent robustes aux légères translations.

Chaque choix architectural produit un effet mesurable :
- **Activation** : remplacer `Sigmoid` par `ReLU` (`part2_lenet_baseline → part2_cnn_ref`) fait bondir l'accuracy test de **+2,89 points** (`0,8609 → 0,8898`) tout en réduisant le temps d'entraînement (`23,45 s → 17,21 s`) grâce à l'absence de saturation sur les entrées positives.
- **Padding** : supprimer `p1=2` (`p1=0`) réduit l'information de bordure et fait baisser `val_acc` de `0,8999` à `0,8971` (au prix de `44 426` paramètres contre `61 706`).
- **Stride** : passer à `s1=2` dès la première couche détruit prématurément la résolution spatiale et provoque la plus forte chute de l'étude (`val_acc = 0,8672`, `-3,27` points).
- **Pooling** : résultat notable sur ce jeu centré en niveaux de gris, **`AvgPool` dépasse `MaxPool`** de **+1,18 point** (`0,9117` contre `0,8999`, `val_loss` passant de `0,2841` à `0,2543`), probablement parce qu'il préserve la densité globale des textures de tissu plutôt que de ne retenir que les pics d'activation.
- **Capacité et convolution `1×1`** : doubler les filtres (`12/32`) atteint `0,9107` mais presque double les paramètres (`117 078`), tandis que l'ajout d'une convolution `1×1` améliore `part2_cnn_ref` de **+0,97 point** (`0,9096`) pour seulement **+272 paramètres** (`+0,44 %`), confirmant son excellent rapport gain/coût.

---

## 5. Partie III — Modèles séquentiels : RNN, LSTM, GRU et Seq2Seq (Tatoeba fra-eng)

### 5.1 Fondements théoriques

#### Modèle de langage et perplexité
Un modèle de langage attribue une probabilité jointe à une séquence $(x_1, \dots, x_T)$ via la règle de chaîne :
$$P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1}).$$

Les modèles $n$-grammes tronquent ce passé à $n-1$ tokens, ce qui souffre de sparsité et d'incapacité à modéliser des dépendances longues. La qualité est évaluée par la **perplexité** :
$$\text{PPL} = \exp\!\left(-\frac{1}{T}\sum_{t=1}^{T}\log P(x_t \mid x_{<t})\right).$$

#### RNN, BPTT, gradient clipping, LSTM et GRU
Un RNN maintient un état caché $\mathbf{h}_t = \phi(\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h)$. Son apprentissage par **rétropropagation à travers le temps (BPTT)** fait apparaître un produit de jacobiens $\prod_{i=k+1}^t \partial\mathbf{h}_i/\partial\mathbf{h}_{i-1}$, source des gradients évanescents ou explosifs. Le **gradient clipping** renormalise le gradient global dès que $\|\mathbf{g}\|_2 > \theta$ :
$$\mathbf{g} \leftarrow \min\!\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}.$$

Les **LSTM** ajoutent une mémoire explicite $\mathbf{c}_t$ régulée par trois portes (oubli, entrée, sortie), créant un chemin additif $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$ favorable à la propagation du gradient. Les **GRU** simplifient cette mécanique en deux portes (mise à jour $\mathbf{z}_t$, réinitialisation $\mathbf{r}_t$) sans état de cellule séparé.

#### Architecture Seq2Seq, teacher forcing, décodage et BLEU
Pour la traduction $\mathbf{x}_{1:T_s} \to \mathbf{y}_{1:T_t}$, un encodeur-décodeur factorise $P(\mathbf{y}_{1:T_t}\mid \mathbf{x}_{1:T_s}) = \prod_{t=1}^{T_t} P(y_t \mid y_{<t}, \mathbf{c})$. La perte est une entropie croisée masquée $\mathcal{L} = \frac{\sum_t m_t \ell_t}{\sum_t m_t}$ ignorant `<pad>`. Durant l'entraînement, le **teacher forcing** fournit la vérité terrain $y^\star_{t-1}$ au décodeur (stabilisant la convergence mais introduisant un *exposure bias*). À l'inférence, le **décodage glouton** retient l'`argmax` local tandis que le **beam search** maintient les $k$ meilleures hypothèses selon un score normalisé en longueur :
$$\text{score}(\mathbf{y}) = \frac{1}{T^\alpha}\sum_{t=1}^T \log P(y_t \mid y_{<t}, \mathbf{x}).$$

La qualité est mesurée par le score **BLEU** de corpus : $\text{BLEU} = \text{BP} \cdot \exp\!\left(\frac{1}{4}\sum_{n=1}^4 \log p_n\right)$ avec $\text{BP} = \exp(1 - r/c)$ si $c < r$ sinon $1$.

### 5.2 Préparation du corpus Tatoeba (`fra-eng`)

À partir des **167 130** lignes brutes de `data/tatoeba/fra-eng/fra.txt`, le pipeline (`src/part3_seq/data.py`) normalise les espaces insécables/apostrophes, sépare la ponctuation, découpe les élisions françaises (`j'`, `l'`, `d'`, `c'`, `qu'`, …), filtre les phrases de `2` à `12` tokens et **déduplique strictement sur la phrase française source** (**143 540** paires uniques éligibles). Un échantillon reproductible (`seed=42`) de **25 000** paires est ensuite découpé en `20 000` train / `2 500` validation / `2 500` test :

- Longueur moyenne : `7,47` tokens en français, `6,77` tokens en anglais (`num_steps = 13` avec `<bos>`/`<eos>`).
- Vocabulaires construits exclusivement sur `train` (`min_freq = 2`) : **4 880** tokens français (taux `<unk>` : `5,43 %` val, `5,13 %` test) et **3 584** tokens anglais (`3,56 %` val, `3,12 %` test).
- Vérification automatisée dans `tests/test_part3_seq.py` : aucune phrase source française partagée entre `train`, `val` et `test`, et concordance exacte entre `masked_cross_entropy_loss` et `nn.CrossEntropyLoss(ignore_index=pad_idx)`.

### 5.3 Résultats — Modèles de langage français (`outputs/tables/part3_lm/lm_comparison.csv`)

Tous les modèles neuronaux partagent `embed_dim=128`, `hidden_size=256`, `dropout=0.2`, `lr=0.003`, `batch_size=128`.

| Modèle | Cellule | Couches | Clip `θ` | Meilleure époque / total | `val_nll` | `val_ppl` | `test_nll` | `test_ppl` | `test_acc` | Grad moy. / pic | Paramètres | Temps (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Bigramme (Laplace) | n-gram | 0 | n/a | — | 5,1974 | 180,80 | 5,1969 | 180,70 | — | — | 0 | 0,00 |
| `part3_lm_rnn_noclip` | RNN | 1 | `None` | 6 / 10 | 3,2996 | 27,10 | 3,2634 | 26,14 | 0,3722 | 0,561 / 1,710 | 1 977 616 | 14,20 |
| `part3_lm_rnn_clip` | RNN | 1 | `1.0` | 8 / 12 | 3,2974 | 27,04 | 3,2705 | 26,33 | 0,3754 | 0,564 / 1,708 | 1 977 616 | 17,91 |
| **`part3_lm_lstm`** | **LSTM** | **1** | **`1.0`** | **8 / 12** | **3,1412** | **23,13** | **3,1029** | **22,26** | **0,3882** | **0,309** / 1,792 | 2 274 064 | 18,82 |
| `part3_lm_gru` | GRU | 1 | `1.0` | 6 / 10 | 3,1761 | 23,95 | 3,1407 | 23,12 | 0,3869 | 0,403 / 1,518 | 2 175 248 | 15,41 |
| `part3_lm_gru_2layer` | GRU | 2 | `1.0` | 8 / 12 | 3,1686 | 23,77 | 3,1331 | 22,95 | **0,3893** | 0,420 / 1,621 | 2 570 000 | 21,49 |

![Courbes d'apprentissage LM](../outputs/figures/part3_lm/lm_learning_curves.png)

![Effet du gradient clipping](../outputs/figures/part3_lm/gradient_clipping_effect.png)

**Constatations clés** :
- Le passage du bigramme aux réseaux récurrents divise la perplexité par **8,1** (`180,70 → 22,26` sur test).
- Sur ces phrases courtes (`T ≤ 13`), la norme du gradient du RNN reste modérée (pic à `1,71`), de sorte que le clipping à `θ=1.0` n'apporte qu'un léger gain en validation (`27,10 → 27,04`) en écrêtant les pics ponctuels. L'amélioration déterminante provient des **portes** : le **LSTM** réduit la perplexité validation de **14,5 %** par rapport au RNN clippé (`27,04 → 23,13`) avec une norme moyenne de gradient près de deux fois plus faible (`0,309` contre `0,564`).
- Le **GRU 1 couche** offre le meilleur compromis vitesse/perplexité (`15,41 s`, `23,12` test PPL), et le passage à 2 couches améliore légèrement la perplexité (`23,95 → 23,77` val) au prix de `+395k` paramètres et `+6 s`.

#### Exemples de génération française (`part3_lm_lstm`, `outputs/tables/part3_lm/lm_generation_samples.csv`)

| Amorce | Décodage glouton | Échantillonnage ($T=0,8$) |
|---|---|---|
| `je suis` | `je suis désolé, je ne vous ai pas vue.` | `je suis désolé de ne pas avoir répondu à tom d'être en train` |
| `il fait` | `il fait sombre.` | `il fait de la réaction de la vie.` |
| `nous avons` | `nous avons tous besoin de l'aide.` | `nous avons une expérience de fois.` |
| `c'est` | `c'est un bon endroit.` | `c'est un peu plus fort.` |
| `j'ai` | `j'ai été blessé par un essaim de café.` | `j'ai rendu visite dans une heure.` |

Les générations gloutonnes sont grammaticalement très plausibles mais illustrent aussi la limite sémantique d'un petit modèle de langage (`"un essaim de café"`).

### 5.4 Résultats — Traduction automatique Seq2Seq (`fr → en`)

#### Effet du teacher forcing (`outputs/tables/part4_seq2seq/seq2seq_training_comparison.csv`)

| Expérience | Teacher forcing | Meilleure époque / total | `val_loss` | `val_ppl` | `val_bleu` (glouton, 1k) | Paramètres | Temps (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`part4_seq2seq_gru`** | **1,0** | **17 / 22** | **1,9369** | **6,94** | **0,2391** | 3 583 488 | **51,11** |
| `part4_seq2seq_gru_tf05` | 0,5 | 20 / 25 | 2,0486 | 7,76 | 0,2363 | 3 583 488 | 83,56 |

![Courbes Seq2Seq](../outputs/figures/part4_seq2seq/seq2seq_learning_curves.png)

Le teacher forcing pur (`1.0`) converge plus vite (`51,11 s` contre `83,56 s`, grâce au calcul vectorisé) et obtient une meilleure perte de validation (`1,9369` contre `2,0486`) ainsi qu'un BLEU validation légèrement supérieur (`0,2391` contre `0,2363`).

#### Comparaison des stratégies de décodage sur validation (1 000 phrases) (`outputs/tables/part4_seq2seq/decoding_validation_comparison.csv`)

| Stratégie | `k` | `α` | `BLEU-4` | `p1` | `p2` | `p3` | `p4` | `BP` | Long. moy. (réf. 6,74) | Latence (ms/ph.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Glouton | 1 | 0,0 | 0,2391 | 0,6107 | 0,3014 | 0,1902 | 0,1233 | 0,9329 | 6,305 | **2,94** |
| Beam | 3 | 0,0 | 0,2475 | **0,6384** | **0,3242** | **0,2088** | **0,1416** | 0,8849 | 6,008 | 6,55 |
| Beam | 3 | 0,6 | 0,2486 | 0,6251 | 0,3174 | 0,2037 | 0,1360 | 0,9132 | 6,182 | 6,33 |
| Beam | 3 | 1,0 | 0,2480 | 0,6128 | 0,3097 | 0,1963 | 0,1287 | **0,9423** | **6,365** | 6,27 |
| **Beam (retenu)** | **5** | **0,6** | **0,2503** | 0,6242 | 0,3196 | 0,2062 | 0,1373 | 0,9129 | 6,180 | 10,76 |

Cette table illustre concrètement le rôle de la pénalisation de longueur : à `k=3`, sans normalisation (`α=0.0`), les précisions n-grammes sont maximales mais le faisceau favorise les phrases courtes (`6,01` tokens, `BP = 0,8849`). Porter `α` à `0,6` puis `1,0` rallonge les hypothèses (`6,18` puis `6,37` tokens, `BP = 0,9423`), atteignant le meilleur compromis BLEU avec `k=5, α=0.6`.

#### Évaluation finale sur le jeu de test complet (2 500 phrases) (`outputs/tables/part4_seq2seq/final_test_translation.csv`)

| Stratégie | `BLEU-4` | `p1` | `p2` | `p3` | `p4` | `BP` | Long. moy. (réf. 6,80) | Temps total (s) | Latence (ms/ph.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Glouton | 0,2380 | 0,6178 | 0,3022 | 0,1897 | 0,1238 | **0,9251** | 6,312 | **7,41** | **2,96** |
| **Beam (`k=5, α=0.6`)** | **0,2556** | **0,6389** | **0,3276** | **0,2112** | **0,1452** | 0,9032 | 6,175 | 26,24 | 10,50 |

Le beam search améliore le score BLEU-4 de **+0,0176** (`+7,4 %` en relatif) sur l'ensemble de test, pour un coût de décodage multiplié par **3,5×** (`2,96 → 10,50 ms/phrase`).

![Comparaison des décodages](../outputs/figures/part4_seq2seq/decoding_comparison.png)

#### Effet de la longueur source (`outputs/tables/part4_seq2seq/bleu_by_length_test_beam.csv`)

| Tranche (tokens fr) | Effectif (test) | BLEU-4 (beam) |
|---|---:|---:|
| `2–4` | 192 | 0,2768 |
| `5–7` | 1 076 | **0,2832** |
| `8–9` | 709 | 0,2494 |
| `10–12` | 523 | **0,2279** |

![BLEU selon la longueur source](../outputs/figures/part4_seq2seq/bleu_by_source_length.png)

La chute de **-5,53 points BLEU** entre les phrases moyennes (`5–7` tokens : `0,2832`) et les plus longues (`10–12` tokens : `0,2279`) met en évidence le **goulot d'étranglement du vecteur contexte fixe** : l'encodeur doit comprimer toute la phrase source dans un seul vecteur de dimension 256.

#### Exemples qualitatifs de traduction (`outputs/tables/part4_seq2seq/qualitative_examples.csv`)

| Catégorie | Source (fr) | Référence (en) | Glouton | Beam (`k=5, α=0.6`) |
|---|---|---|---|---|
| Réussite | `je ne sais pas où est tom.` | `i don't know where tom is.` | `i don't know where tom is.` | `i don't know where tom is.` |
| Réussite | `je veux m'entretenir avec vous au sujet de ce rapport.` | `i want to talk to you about this report.` | `i want to talk to you about this report.` | `i want to talk to you about this report.` |
| Gain beam | `la prochaine fois, vous ne serez pas aussi chanceuse.` | `next time, you won't be so lucky.` | `the bus will be determined on you, so not.` *(0,15)* | `next time, you won't be so lucky.` *(1,00)* |
| Gain beam | `est-ce que ça veut dire quelque chose pour toi?` | `does that mean something to you?` | `is that that something that you want to try?` *(0,17)* | `does that mean something to you?` *(1,00)* |
| Gain beam | `tom avait un couteau.` | `tom had a knife.` | `tom was a national father.` *(0,26)* | `tom had a knife.` *(1,00)* |
| Erreur | `n'interrompez pas!` | `don't interrupt.` | `don't.` | `don't.` |
| Erreur | `il pèse soixante-dix kilos.` | `he weighs 70 kilos.` | `he.` | `he.` |

### 5.5 Analyse critique et question de synthèse — Partie III

> **Question de synthèse – Partie III** : *Dans quelle mesure les architectures récurrentes permettent-elles de modéliser efficacement une séquence réelle, et comment justifier le passage d'un RNN simple vers un LSTM/GRU puis vers un schéma encodeur–décodeur pour une tâche de génération ou de traduction ?*

Les architectures récurrentes traitent naturellement les séquences de longueur variable tout en partageant leurs poids à travers le temps. Le passage d'un modèle bigramme (`180,70` PPL) à un RNN simple (`26,14` PPL) prouve l'intérêt décisif d'une mémoire cachée continue. Cependant, les produits jacobiens du BPTT rendent le RNN simple moins stable (`grad_norm_mean = 0,564` contre `0,309` pour le LSTM) et limitent sa capacité mémorielle. Le passage au **LSTM** ou au **GRU** se justifie donc empiriquement et théoriquement : leurs portes apprennent dynamiquement à conserver ou effacer l'information, abaissant la perplexité test de **~12 % à ~15 %** (`26,33 → 22,26` pour le LSTM, `23,12` pour le GRU).

Toutefois, un modèle de langage auto-régressif unidirectionnel ne peut pas directement aligner deux séquences de longueurs et d'ordres différents. Le passage au schéma **encodeur–décodeur (Seq2Seq)** dissocie l'analyse de la source (avec `pack_padded_sequence` pour ignorer `<pad>`) de la génération conditionnelle de la cible. Nos expériences montrent que cette architecture produit des traductions remarquables (`BLEU = 0,2556` avec beam search `k=5, α=0.6`, corrigeant des erreurs sévères du glouton), tout en révélant deux limites structurelles :
1. Le **biais de brièveté** et les **mots rares (`<unk>`)** : les cas d'échec (`"don't."`, `"he."`) surviennent lorsqu'un mot inconnu provoque l'émission prématurée de `<eos>`.
2. Le **goulot d'étranglement du contexte fixe** : la chute du BLEU de `0,2832` (5–7 tokens) à `0,2279` (10–12 tokens) motive directement l'étape historique suivante : les mécanismes d'**attention** puis les **Transformers**.

---

## 6. Question transversale finale

> *Comment le deep learning adapte-t-il ses architectures à la structure des données — tabulaire, image et séquentielle — et pourquoi un même paradigme d'apprentissage supervisé doit-il être décliné différemment selon la géométrie, la dépendance locale, la temporalité et la représentation des données ?*

Les trois parties de ce projet démontrent qu'un réseau de neurones performant n'est jamais une simple accumulation de couches denses : c'est un **encodage architectural de la structure inductive des données** (symétries, invariances et dépendances).

| Critère | Données tabulaires (MLP) | Images (CNN / LeNet) | Séquences (RNN / LSTM / GRU / Seq2Seq) |
|---|---|---|---|
| **Géométrie** | Vecteur plat sans ordre spatial ni temporel | Grille 2D régulière à canaux multiples | Chaîne 1D ordonnée de longueur variable |
| **Dépendance clé** | Interactions globales entre attributs hétérogènes | Corrélations spatiales locales et stationnaires | Dépendances causales / temporelles à courte et longue portée |
| **Biais inductif** | Aucune hypothèse spatiale (couches entièrement connectées) | Localité, partage spatial des poids, pooling | Partage temporel des poids, récurrence d'état caché, portes |
| **Perte / métrique** | Cross-entropy ; F1 / précision / rappel (déséquilibre) | Cross-entropy ; accuracy / F1 macro | Cross-entropy masquée ; perplexité / BLEU |
| **Preuve expérimentale** | `xavier` bat `constant` et la rég. logistique (+2,50 pts F1) | CNN bat le MLP (+1,72 pt acc.) avec **3,8× moins** de paramètres | LSTM bat RNN (-15 % PPL) et beam bat glouton (+7,4 % BLEU) |

Un même paradigme — `données → forward → perte → rétropropagation → mise à jour des paramètres` — s'exécute partout via le même `Trainer` générique dans `src/common/trainer.py`. Pourtant, imposer l'architecture d'une modalité à une autre échoue ou gaspille la capacité : un MLP sur Fashion-MNIST a besoin de `235 146` paramètres pour faire moins bien qu'un CNN de `61 706` paramètres ; un modèle bigramme sans mémoire reste bloqué à `180,7` de perplexité alors qu'un LSTM descend à `22,26` ; et un encodeur-décodeur à vecteur fixe décroche sur les phrases longues. L'ingénierie en deep learning consiste précisément à aligner la **topologie du modèle**, la **fonction de perte** (pondération, masquage) et la **stratégie d'inférence** (seuil, beam search) sur la nature statistique de la tâche.

---

## 7. Limites, perspectives et conclusion

### Limites principales
- **Partie I** : pas de comparaison directe avec un arbre boosté (XGBoost/LightGBM) ni d'étude d'optimisation de seuil de classification sur le F1.
- **Partie II** : évaluation sur un dataset en niveaux de gris centré (`28×28`) ; des architectures plus profondes (normalisation par lots, connexions résiduelles, augmentation de données) n'ont pas été explorées.
- **Partie III** : sous-ensemble de `25 000` paires courtes (`≤ 12` tokens), vocabulaire par mots (taux `<unk>` ~`5 %` en français) et absence de mécanisme d'attention, ce qui pénalise les phrases longues et les mots rares. Le score BLEU reste une métrique lexicale qui ne capture pas pleinement les paraphrases sémantiquement valides.

### Perspectives naturelles
1. Intégrer un modèle à arbres boostés et des *embeddings* d'entités catégorielles pour la partie tabulaire.
2. Ajouter `BatchNorm`, connexions résiduelles et *data augmentation* sur CIFAR-10 pour la vision.
3. Introduire l'**attention de Bahdanau/Luong**, une tokenisation en sous-mots (**BPE**) et une architecture **Transformer** pour lever le goulot d'étranglement du contexte fixe en traduction.

### Conclusion
Les objectifs théoriques, méthodologiques et expérimentaux des trois parties ont été intégralement remplis de manière reproductible, vérifiés par une suite de **35 tests automatisés** et exécutés sur GPU CUDA. Les résultats confirment concrètement que le choix du biais inductif architectural, la rigueur du prétraitement et l'analyse critique des métriques sont indissociables de la réussite d'un projet de deep learning.

---

## 8. Annexe expérimentale

### Fichiers de synthèse et figures produits dans `outputs/`

- **Partie I — MLP (`Adult Income`)** :
  - Tableaux : `outputs/tables/part1_mlp/baselines_vs_best_mlp.csv`, `init_and_arch_comparison.csv`, `named_parameters_custom_mlp.csv`, `symmetry_diagnostic.csv`
  - Figures : `outputs/figures/part1_mlp/init_comparison_curves.png`, `best_mlp_learning_curves.png`, `best_mlp_confusion_matrix_test.png`, `baselines_vs_best_mlp.png`
- **Partie II — CNN (`Fashion-MNIST`)** :
  - Tableaux : `outputs/tables/part2_cnn/manual_ops_verification.csv`, `lenet_shapes.csv`, `dimension_checks.csv`, `ablation_study.csv`, `all_models_validation.csv`, `final_test_comparison.csv`
  - Figures : `outputs/figures/part2_cnn/sample_images.png`, `edge_detection_demo.png`, `ablation_comparison.png`, `lenet_vs_improved_vs_mlp.png`, `feature_maps_conv1_conv2.png`, `best_cnn_confusion_matrix_test.png`
- **Partie III — LM (`Tatoeba fra-eng`)** :
  - Tableaux : `outputs/tables/part3_lm/lm_comparison.csv`, `lm_generation_samples.csv`
  - Figures : `outputs/figures/part3_lm/lm_learning_curves.png`, `gradient_clipping_effect.png`, `lm_model_comparison.png`
- **Partie IV — Seq2Seq (`fra → eng`)** :
  - Tableaux : `outputs/tables/part4_seq2seq/seq2seq_training_comparison.csv`, `decoding_validation_comparison.csv`, `final_test_translation.csv`, `bleu_by_length_test_beam.csv`, `qualitative_examples.csv`
  - Figures : `outputs/figures/part4_seq2seq/seq2seq_learning_curves.png`, `decoding_comparison.png`, `bleu_by_source_length.png`
