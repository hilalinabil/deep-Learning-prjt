# Projet de fin de module — Deep Learning (EMSI Casablanca, 2026–2027)

Conception, implémentation, comparaison et analyse critique de modèles de deep learning sous PyTorch pour :
- **Partie I** : données tabulaires (MLP sur *Adult Income*) ;
- **Partie II** : données images (CNN / LeNet sur *Fashion-MNIST*) ;
- **Partie III** : données séquentielles (RNN, LSTM, GRU et Seq2Seq sur *Tatoeba fra-eng*).

## Structure du dépôt

```
configs/            un fichier YAML par expérience
src/common/         graine, device, configuration, entraîneur, métriques, figures
src/part1_mlp/      Partie I — MLP (données, modèles, exécution)
src/part2_cnn/      Partie II — CNN (données, opérations manuelles, modèles, exécution)
src/part3_seq/      Partie III — RNN/LSTM/GRU et Seq2Seq
tests/              tests automatisés (pytest)
notebooks/          notebook principal exécutable de bout en bout
outputs/            checkpoints/, figures/, tables/, logs/, smoke/
report/             rapport académique et checklist d'évaluation
docs/               sujet officiel et fiches de synthèse du cours
```

## Installation (en cours — Phase 0)

Les commandes exactes d'installation et d'exécution seront complétées au fil des phases validées.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```
