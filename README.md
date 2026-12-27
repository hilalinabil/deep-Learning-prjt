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
| III | Séquences | RNN, LSTM, GRU, Seq2Seq | Tatoeba fra-eng | Perplexité, BLEU | 35 pts |
 
## État d'avancement
 
| Phase | Contenu | Statut |
|---|---|---|
| 0 | Fondations : structure, utilitaires, entraîneur, tests | En cours |
| 1 | MLP sur Adult Income | À venir |
| 2 | CNN sur Fashion-MNIST | À venir |
| 3 | Modèles de langage RNN, LSTM, GRU | À venir |
| 4 | Traduction Seq2Seq (français → anglais) | À venir |
| 5 | Rapport et livraison | À venir |
 
## Architecture
 
```
configs/            un fichier YAML par expérience
src/common/         graine, device, configuration, entraîneur, métriques, figures
src/part1_mlp/      Partie I : données, modèles, exécution
src/part2_cnn/      Partie II : données, opérations manuelles, modèles, exécution
src/part3_seq/      Partie III : données, vocabulaire, modèles, décodage, exécution
tests/              tests automatisés (pytest)
notebooks/          notebook principal
outputs/            checkpoints/, figures/, tables/, logs/, smoke/
report/             rapport académique et checklist d'évaluation
docs/               sujet officiel et fiches de synthèse du cours
```
 
Les dépendances vont dans un seul sens :
 
```
configuration → données → modèles → entraînement → évaluation
```
 
Les modèles ne lisent aucun fichier, l'entraîneur ne trace aucune figure et le notebook se limite à appeler le code de `src/`.
 
## Installation
 
```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```
 
Le code utilise un GPU CUDA s'il est disponible, et le CPU sinon.
 
## Exécution
 
Lancer les tests :
 
```bash
pytest -q
```
 
Les commandes d'exécution de chaque partie seront ajoutées après validation de la phase correspondante.
 
Chaque pipeline proposera une option `--smoke` (petit sous-ensemble, une époque) pour vérifier rapidement son fonctionnement. Ses sorties sont isolées dans `outputs/smoke/` et ne figurent pas dans le rapport.
 
## Contenu des expériences
 
### Partie I : MLP
- Deux implémentations : `nn.Sequential` et classe personnalisée.
- Comparaison des initialisations gaussienne, constante et Xavier.
- Sauvegarde et rechargement du meilleur modèle.
- Comparaison avec une classe majoritaire et une régression logistique.
 
### Partie II : CNN
- Corrélation croisée, max-pooling et average-pooling programmés manuellement.
- LeNet de référence, puis variante avec ReLU et max-pooling.
- Étude du padding, du stride, du pooling, du nombre de filtres et de la convolution 1×1.
- Visualisation des cartes de caractéristiques et comparaison avec un MLP.
 
### Partie III : modèles séquentiels
- Modèles de langage RNN, LSTM et GRU sur les phrases françaises.
- Effet du gradient clipping.
- Encodeur–décodeur GRU avec teacher forcing.
- Décodage glouton et beam search.
 
## Reproductibilité et méthodologie
 
- Graine fixée à 42 pour `random`, NumPy et PyTorch.
- Prétraitements et vocabulaires ajustés sur le seul ensemble d'apprentissage.
- Choix des modèles sur la validation ; le test est réservé à l'évaluation finale.
- Pour chaque exécution : configuration, métriques par époque, meilleur `state_dict`, temps d'entraînement et nombre de paramètres.
- Tout chiffre du rapport doit provenir d'un fichier de `outputs/`.
 
## Résultats
 
Cette section sera complétée à partir des fichiers produits dans `outputs/tables/`.
 
| Partie | Meilleur modèle | Métrique principale | Valeur (test) |
|---|---|---|---|
| I | — | F1 | — |
| II | — | Accuracy | — |
| III (langage) | — | Perplexité | — |
| III (traduction) | — | BLEU | — |
 
## Livrables
 
- [ ] Rapport scientifique structuré
- [ ] Code source complet et commenté
- [ ] Notebook principal exécutable
- [ ] Annexe expérimentale (courbes, tableaux, métriques, visualisations)
 
---
 
*Projet individuel réalisé dans le cadre du module Deep Learning.*
 