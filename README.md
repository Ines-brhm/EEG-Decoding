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
data/
  raw/           # signaux EEG bruts (non versionnés)
  processed/     # données prétraitées (non versionnées)
notebooks/       # explorations et visualisations
src/
  acquisition/   # chargement / enregistrement des signaux
  preprocessing/ # filtrage, découpage en epochs, normalisation
  models/        # modèles de classification
models/          # modèles entraînés (non versionnés)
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

## Équipe par ordre alphabétique (NOM Prénom)
BOUABCHA Kamel
BOUDER Chiraz
BRAHIMI Ines
DJAILEB Adem Elyass
HAMADI Ramzi
KABOUDI Mohamed Nacer
KESSOUAR Abderraouf
SERIDI Haithem
