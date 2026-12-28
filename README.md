# Projet de fin de module — Deep Learning

**EMSI Casablanca · Filière Informatique · Année universitaire 2026–2027**

Conception, implémentation, comparaison et analyse critique de modèles de deep learning sous PyTorch pour des données tabulaires, des images et des séquences.

> **Problématique** : comment le deep learning adapte-t-il ses architectures à la structure des données, et pourquoi un même paradigme d'apprentissage supervisé doit-il être décliné différemment ?

## Sommaire

- [Vue d'ensemble](#vue-densemble)
- [État d'avancement](#état-davancement)
- [Architecture](#architecture)
- [Installation](#installation)
- [Exécution](#exécution)
- [Contenu des expériences](#contenu-des-expériences)
- [Reproductibilité et méthodologie](#reproductibilité-et-méthodologie)
- [Résultats](#résultats)
- [Livrables](#livrables)

## Vue d'ensemble

| Partie | Données | Modèles | Jeu de données | Métriques | Barème |
|---|---|---|---|---|---|
| I | Tabulaires | MLP | Adult Income | Accuracy, precision, recall, F1, matrice de confusion | 30 pts |
| II | Images | CNN / LeNet | Fashion-MNIST | Accuracy, nombre de paramètres, temps | 35 pts |
| III | Séquences | RNN, LSTM, GRU, Seq2Seq | Tatoeba `fra-eng` | Perplexité, BLEU | 35 pts |

## État d'avancement

| Phase | Contenu | Statut |
|---|---|---|
| 0 | Fondations : structure, utilitaires, entraîneur, tests | Terminé |
| 1 | MLP sur Adult Income | Terminé |
| 2 | CNN sur Fashion-MNIST | Terminé |
| 3 | Modèles de langage RNN, LSTM, GRU | Terminé |
| 4 | Traduction Seq2Seq (français → anglais) | Terminé |
| 5 | Rapport, notebook principal et livraison | Terminé |

## Architecture

```
configs/            un fichier YAML par expérience
src/common/         graine, device, configuration, entraîneur, métriques, figures
src/part1_mlp/      Partie I : données, modèles, exécution
src/part2_cnn/      Partie II : données, opérations manuelles, modèles, exécution
src/part3_seq/      Partie III & IV : vocabulaire, données, modèles, décodage, exécution
tests/              tests automatisés (pytest)
notebooks/          notebook principal exécutable
outputs/            checkpoints/, figures/, tables/, logs/, smoke/
report/             rapport académique et checklist d'évaluation
docs/               sujet officiel et fiches de synthèse du cours
```

Les dépendances vont dans un seul sens :

```
configuration → données → modèles → entraînement → évaluation
```

Les modèles ne lisent aucun fichier, l'entraîneur ne trace aucune figure et le notebook se limite à appeler le code de `src/` et à présenter les artefacts générés.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Le code utilise un GPU CUDA s'il est disponible (`NVIDIA GeForce RTX 3050 Laptop GPU` utilisé pour les résultats ci-dessous), et le CPU sinon.

## Exécution

Lancer l'ensemble des tests automatisés (35 tests) :

```bash
pytest -q
```

Reproduire chaque partie :

```bash
# Partie I : MLP sur Adult Income
python -m src.part1_mlp.run --all

# Partie II : CNN / LeNet sur Fashion-MNIST
python -m src.part2_cnn.run --all

# Partie III : Modèles de langage (Bigramme, RNN, LSTM, GRU) sur Tatoeba fra
python -m src.part3_seq.run_lm --all

# Partie IV : Traduction Seq2Seq GRU (fr -> en) + glouton / beam search
python -m src.part3_seq.run_seq2seq --all
```

Chaque pipeline accepte l'option `--smoke` (sous-ensemble réduit, exécution rapide) dont les sorties sont isolées dans `outputs/smoke/`.

Exécuter le notebook principal :

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/projet_deep_learning.ipynb
```

## Contenu des expériences

### Partie I : MLP
- Deux implémentations équivalentes : `nn.Sequential` et classe personnalisée (`max_abs_diff = 0.0`).
- Comparaison des initialisations gaussienne, constante (avec diagnostic de symétrie) et Xavier.
- Sauvegarde et rechargement bit-exact du meilleur modèle sur GPU.
- Comparaison avec une classe majoritaire et une régression logistique.

### Partie II : CNN
- Corrélation croisée, convolution `1×1`, max-pooling et average-pooling programmés manuellement et vérifiés face à PyTorch.
- LeNet de référence (`Sigmoid + AvgPool`), puis variante améliorée (`ReLU + MaxPool`).
- Étude d'ablation : padding, stride, type de pooling, nombre de filtres et convolution `1×1`.
- Visualisation des cartes de caractéristiques et comparaison avec un MLP.

### Partie III & IV : modèles séquentiels
- Pipeline Tatoeba `fra-eng` (25 000 paires uniques `2–12` tokens, déduplication stricte anti-fuite sur la phrase source).
- Modèles de langage : bigramme (Laplace), RNN sans/avec clipping, LSTM, GRU et GRU 2 couches.
- Effet du gradient clipping (`θ = 1.0`) suivi pas à pas.
- Encodeur–décodeur GRU avec `pack_padded_sequence`, perte masquée et teacher forcing (`1.0` vs `0.5`).
- Comparaison du décodage glouton et du beam search (`k = 3, 5`, `α = 0.0, 0.6, 1.0`), BLEU par longueur et exemples qualitatifs.

## Reproductibilité et méthodologie

- Graine fixée à `42` pour `random`, NumPy et PyTorch.
- Prétraitements et vocabulaires ajustés sur le seul ensemble d'apprentissage.
- Choix des modèles et hyperparamètres de décodage sur la validation ; le test est réservé à l'évaluation finale.
- Pour chaque exécution : configuration, métriques par époque, meilleur `state_dict`, temps d'entraînement et nombre de paramètres.
- Tout chiffre du rapport provient d'un fichier de `outputs/`.

## Résultats

Chiffres finaux sur les ensembles de test (issus de `outputs/tables/`) :

| Partie | Meilleur modèle | Métrique principale | Valeur (test) |
|---|---|---|---|
| I | `part1_mlp_init_xavier` | F1 (binaire) | **0,6776** (Acc = 0,8574) |
| II | `part2_ablation_avgpool` | Accuracy | **0,9023** (F1 macro = 0,9025) |
| III (langage) | `part3_lm_lstm` | Perplexité | **22,26** (vs 180,70 bigramme) |
| III (traduction) | `part4_seq2seq_gru` (`beam k=5, α=0.6`) | BLEU-4 | **0,2556** (vs 0,2380 glouton) |

## Livrables

- [x] Rapport scientifique structuré ([report/rapport.md](report/rapport.md) et [checklist](report/checklist_evaluation.md))
- [x] Code source complet et commenté (`src/`)
- [x] Notebook principal exécutable ([notebooks/projet_deep_learning.ipynb](notebooks/projet_deep_learning.ipynb))
- [x] Annexe expérimentale (`outputs/figures/`, `outputs/tables/`, `outputs/logs/`)

---

*Projet individuel réalisé dans le cadre du module Deep Learning.*
