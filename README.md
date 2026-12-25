# EEG-Decoding — Projet PING

> Une IA peut-elle deviner ce qu'une personne regarde, juste à partir de son activité cérébrale ?

## Problème
Comprendre l'activité électrique du cerveau lorsqu'une personne regarde une image.

## Objectif
Déterminer si l'IA peut retrouver des informations sur l'image observée à partir des signaux EEG.

## Principe
1. Une personne regarde des images en portant un casque EEG.
2. Les signaux cérébraux sont enregistrés.
3. Un modèle d'IA prédit la catégorie de l'image vue.

## Personas
| Rôle | Besoin |
|---|---|
| Ingénieurs d'acquisition | Récupérer les données |
| Développeurs IA | Utiliser le modèle |
| Utilisateurs (selon la tâche) | Personnes avec des troubles mentaux… |
| Techniciens | Installer et entretenir le matériel |
| Volontaires | Porter le casque pendant les enregistrements |

## Structure du dépôt
```
configs/         # réglages des expériences (JSON)
data/
  raw/           # signaux EEG bruts (non versionnés)
  processed/     # données prétraitées (non versionnées)
notebooks/       # explorations, visualisations, lancement sur le serveur GPU
src/
  acquisition/   # chargement / enregistrement des signaux (dont THINGS-EEG2)
  preprocessing/ # filtrage, découpage en epochs, normalisation, vecteurs CLIP des images
  models/        # modèles (dont ATM) et pertes
  training/      # boucles d'entraînement
  evaluation/    # métriques
  utils/         # lancement de calculs en arrière-plan, état de la machine
tests/           # tests automatiques (CPU, données factices)
models/          # modèles entraînés et résultats (non versionnés)
docs/            # documentation, rapports, schémas
```

## Installation
```bash
git clone https://github.com/Ines-brhm/EEG-Decoding.git
cd EEG-Decoding
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Tests (CPU, quelques secondes) : `python -m pytest`

## Modèles

### ATM : identification de l'image vue (THINGS-EEG2)

Encodeur EEG à base de Transformer entraîné à rapprocher l'EEG du vecteur CLIP de l'image vue,
puis évalué sur 200 images jamais vues à l'entraînement.
Explications, protocole et lancement sur le serveur : [docs/atm.md](docs/atm.md).

| Étape | Commande (depuis la racine du dépôt) |
|---|---|
| Données | `python -m src.acquisition.things_eeg2 --racine ~/datasets/things-eeg2 --sujets sub-01` |
| Vecteurs CLIP | `python -m src.preprocessing.clip_features --racine ~/datasets/things-eeg2` |
| Entraînement + évaluation (un modèle par sujet) | `python -m src.training.train_retrieval --config configs/atm.json --donnees ~/datasets/things-eeg2 --sortie models/atm/intra-sujet --sujets sub-01` |
| Entraînement + évaluation (un modèle commun aux 10 sujets) | `python -m src.training.train_retrieval --config configs/atm.json --donnees ~/datasets/things-eeg2 --sortie models/atm/multi-sujets --sujets tous --multi-sujets` |

Sur le serveur GPU, ces étapes se lancent depuis `notebooks/atm_deploiement.ipynb`.

**État** : deux entraînements terminés sur le serveur, évalués parmi 200 images jamais vues
(hasard : 0,5 % en top-1, 2,5 % en top-5).

| Entraînement | top-1 | top-5 | Durée |
|---|---|---|---|
| Un modèle commun aux 10 sujets (moyenne sur les 10) | 23,4 % ± 4,6 | 52,8 % ± 6,8 | 2 h 47 |
| Un modèle propre à sub-01 | 23,0 % | 48,5 % | 18 min |

Détail dans [docs/atm.md](docs/atm.md#résultats--modèle-commun-aux-10-sujets).

### ATM sur THINGS-EEG1

Même modèle sur les données de THINGS-EEG1 préparées par l'équipe (16 personnes), avec un test plus exigeant :
une **personne jamais vue** pendant l'entraînement. Protocole, commandes et durées :
[docs/atm_things_eeg1.md](docs/atm_things_eeg1.md). Notebook : `notebooks/atm_eeg1_deploiement.ipynb`.

**État** : code prêt et testé sur données factices, pas encore lancé sur le serveur.

## Équipe par ordre alphabétique (NOM Prénom)
BOUABCHA Kamel
BOUDER Chiraz
BRAHIMI Ines
DJAILEB Adem Elyass
HAMADI Ramzi
KABOUDI Mohamed Nacer
KESSOUAR Abderraouf
SERIDI Haithem
