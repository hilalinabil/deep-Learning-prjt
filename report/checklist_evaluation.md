# Checklist d'évaluation — Barème officiel (100 points)

Correspondance directe entre les exigences de `docs/Projet_Deep_Learning_EMSI_date_2026-2027.pdf` et les éléments produits dans le dépôt.

## Partie I — MLP / PyTorch (30 points)

- [x] **Compréhension théorique (6 pts)** : `nn.Module`, paramètres, gradient, `state_dict`, `device`, forward/backward → `report/rapport.md` §3.1.
- [x] **Préparation des données (5 pts)** : nettoyage, imputation, encodage one-hot, standardisation sur `train` seul, split stratifié 70/15/15 → `src/part1_mlp/data.py`, `outputs/logs/part1_mlp/dataset_stats.json`.
- [x] **Qualité de l'implémentation (7 pts)** : versions `nn.Sequential` et classe personnalisée strictement équivalentes (`max_abs_diff = 0.0`), `named_parameters()` inspecté → `src/part1_mlp/models.py`, `outputs/tables/part1_mlp/named_parameters_custom_mlp.csv`.
- [x] **Initialisation / sauvegarde / GPU (5 pts)** : gaussienne, constante, Xavier + diagnostic de symétrie ; rechargement bit-exact sur `cuda:0` → `outputs/tables/part1_mlp/symmetry_diagnostic.csv`, `init_and_arch_comparison.csv`.
- [x] **Analyse critique (4 pts)** : comparaison majoritaire / rég. logistique / meilleur MLP, matrice de confusion, déséquilibre → `report/rapport.md` §3.4–3.5.
- [x] **Question de synthèse (3 pts)** : pertinence et limites du MLP sur données tabulaires → `report/rapport.md` §3.5.

## Partie II — CNN (35 points)

- [x] **Théorie et calculs (8 pts)** : localité, partage de poids, hiérarchie, formules dimensionnelles et exemples chiffrés → `report/rapport.md` §4.1, `outputs/logs/part2_cnn/worked_examples.json`, `outputs/tables/part2_cnn/lenet_shapes.csv`.
- [x] **Implémentation manuelle et PyTorch (7 pts)** : `corr2d`, multi-canaux, `1×1`, `max_pool2d`, `avg_pool2d` vérifiés face à PyTorch (écart ≤ `2,38e-6`) → `src/part2_cnn/ops.py`, `outputs/tables/part2_cnn/manual_ops_verification.csv`.
- [x] **Modèle CNN (8 pts)** : LeNet baseline (`Sigmoid + AvgPool`) et variante améliorée (`ReLU + MaxPool/AvgPool`) → `src/part2_cnn/models.py`.
- [x] **Expérimentation comparative (6 pts)** : ablations padding, stride, pooling, filtres, conv `1×1`, et comparaison face au MLP (`0,9023` vs `0,8851` pour `3,8×` moins de paramètres) → `outputs/tables/part2_cnn/ablation_study.csv`, `final_test_comparison.csv`.
- [x] **Interprétation des représentations (3 pts)** : cartes de caractéristiques `conv1`/`conv2` et détection de contours → `outputs/figures/part2_cnn/feature_maps_conv1_conv2.png`, `edge_detection_demo.png`.
- [x] **Question de synthèse (3 pts)** : CNN vs MLP et influence des hyperparamètres architecturaux → `report/rapport.md` §4.5.

## Partie III — RNN / Seq2Seq (35 points)

- [x] **Théorie des séquences (8 pts)** : règle de chaîne, perplexité, BPTT, gradient clipping, portes LSTM/GRU, teacher forcing, beam search, BLEU → `report/rapport.md` §5.1.
- [x] **Implémentation RNN / LSTM / GRU (7 pts)** : modèle de langage unifié paramétrable + comparaison face au bigramme Laplace → `src/part3_seq/models.py`, `outputs/tables/part3_lm/lm_comparison.csv`, `outputs/figures/part3_lm/gradient_clipping_effect.png`.
- [x] **Préparation des données (5 pts)** : nettoyage, élisions françaises, vocabulaires sur `train` seul, tokens spéciaux, padding, masquage, déduplication stricte anti-fuite → `src/part3_seq/vocab.py`, `src/part3_seq/data.py`, `outputs/logs/part3_lm/dataset_stats.json`.
- [x] **Système Seq2Seq (7 pts)** : encodeur GRU (`pack_padded_sequence`) + décodeur conditionnel GRU, perte masquée, teacher forcing `1.0` vs `0.5` → `src/part3_seq/models.py`, `src/part3_seq/run_seq2seq.py`, `outputs/tables/part4_seq2seq/seq2seq_training_comparison.csv`.
- [x] **Décodage et évaluation (5 pts)** : glouton vs beam search (`k=3,5`, `α=0.0,0.6,1.0`), BLEU-4 corpus, latence, analyse par longueur, exemples qualitatifs → `src/part3_seq/decoding.py`, `outputs/tables/part4_seq2seq/decoding_validation_comparison.csv`, `final_test_translation.csv`, `bleu_by_length_test_beam.csv`, `qualitative_examples.csv`.
- [x] **Question de synthèse (3 pts)** : RNN → LSTM/GRU → Seq2Seq et limites du contexte fixe → `report/rapport.md` §5.5.

## Transversal & Livrables

- [x] **Question transversale finale** → `report/rapport.md` §6.
- [x] **Rapport scientifique structuré** → `report/rapport.md`.
- [x] **Code source complet et commenté** → `src/common/`, `src/part1_mlp/`, `src/part2_cnn/`, `src/part3_seq/`.
- [x] **Tests automatisés** → `tests/` (`35/35` réussis).
- [x] **Notebook principal exécutable** → `notebooks/projet_deep_learning.ipynb`.
- [x] **Annexe expérimentale** → `outputs/figures/`, `outputs/tables/`, `outputs/logs/`.
