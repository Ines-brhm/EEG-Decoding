# ATM : retrouver l'image vue à partir de l'EEG

## En une phrase

Une personne regarde une image pendant qu'on enregistre son EEG. On entraîne un réseau (l'encodeur
EEG ATM) à transformer cet EEG en un vecteur proche de celui que CLIP, un modèle d'images, produit
pour la même image. Au test, on donne l'EEG d'une image **jamais vue pendant l'entraînement**,
et le modèle doit la retrouver parmi 200 images candidates.

Référence : Li et al., 2024, *Visual Decoding and Reconstruction via EEG Embeddings with Guided
Diffusion* (NeurIPS). Le code de ce dépôt est écrit par nous ; le dépôt des auteurs
([ncclab-sustech/EEG_Image_decode](https://github.com/ncclab-sustech/EEG_Image_decode)) a seulement
été lu pour comprendre l'architecture.

## Données : THINGS-EEG2

- 10 sujets, 63 canaux, 250 Hz, une fenêtre de 1 s après l'apparition de chaque image.
- **Entraînement** : 1 654 concepts × 10 images = 16 540 images, chacune vue 4 fois.
- **Test** : 200 autres concepts × 1 image, chacune vue 80 fois.
- Source : version prétraitée diffusée sur Hugging Face (`LidongYang/EEG_Image_decode`), la même que
  NICE et ATM, issue des données de Gifford et al. (2022).

`src/acquisition/things_eeg2.py` télécharge un fichier à la fois, le convertit en tableau numpy
simple puis supprime l'original. Le tableau est stocké en **float16** quand l'erreur d'arrondi reste
inférieure à 0,1 % (elle est mesurée et notée dans le fichier `.json` à côté) : un sujet passe ainsi
de 10,4 Go à environ 2,6 Go, et il se lit sans tout charger en mémoire.

```
<racine>/eeg/sub-01/train.npy   (16540, 4, 63, 250)   images × répétitions × canaux × temps
<racine>/eeg/sub-01/test.npy    (200, 80, 63, 250)
<racine>/eeg/sub-01/*.json      type, canaux, temps, erreur d'arrondi, provenance
<racine>/images/                training_images/ et test_images/
<racine>/features/              vecteurs CLIP (étape suivante)
```

## Les trois étapes

| Étape | Module | GPU | Durée indicative |
|---|---|---|---|
| 1. Données | `src.acquisition.things_eeg2` | non | ~10 Go à télécharger par sujet (dépend du réseau) |
| 2. Vecteurs CLIP des images | `src.preprocessing.clip_features` | oui | ~10 min, une seule fois |
| 3. Entraînement + évaluation | `src.training.train_retrieval` | oui | à mesurer |

Sur le serveur, tout se lance depuis le notebook `notebooks/atm_deploiement.ipynb` (voir plus bas).

### 2. Vecteurs CLIP

OpenCLIP ViT-H-14 (poids `laion2b_s32b_b79k`), comme ATM : un vecteur de dimension 1024 par image,
normalisé. Le texte « This picture is <concept> » donne aussi un vecteur par concept.

### 3. Le modèle ATM (`src/models/atm.py`)

1. **Attention entre canaux** : chaque canal EEG devient un « mot » (sa série temporelle projetée en
   dimension 250), avec une position et un mot propre au sujet ; une couche Transformer
   (4 têtes) laisse chaque canal regarder tous les autres.
2. **Convolution temporelle puis spatiale** (reprise de ShallowNet) : 40 filtres temporels, moyenne
   glissante, puis un filtre qui combine les 63 canaux.
3. **Projection** vers un vecteur de dimension 1024 (couche linéaire, bloc résiduel, LayerNorm).

Environ 3,1 millions de paramètres.

### Apprentissage

Perte contrastive de CLIP : dans un lot de 64 essais, chaque essai doit être plus proche du vecteur
de son image que de ceux des 63 autres images (et réciproquement). Poids 0,99 pour l'image, 0,01 pour
le texte du concept. AdamW, taux d'apprentissage 3e-4, 40 epochs, chaque répétition est un exemple
(66 160 exemples par sujet). Réglages dans `configs/atm.json`.

Précision mixte : float16 avec mise à l'échelle des gradients sur la RTX 6000, bfloat16 si le GPU le
permet (A6000).

## Évaluation

- **Identification parmi 200** (top-1, top-5) sur les 200 images de test. Hasard : 0,5 % et 2,5 %.
- **Avec moins de candidates** : 2, 4, 10, 50, 100 (tirages aléatoires répétés 10 fois, graine fixe).
- **Essais moyennés** sur les 80 répétitions, comme dans l'article, **et essai unique**, plus proche
  d'un usage réel (et du futur casque).

**Choix du modèle** : on évalue la **dernière epoch**, fixée à l'avance. Le score de test est affiché
à chaque epoch pour suivre l'apprentissage, mais il ne sert jamais à choisir le modèle (sinon le
résultat serait optimiste). Pour régler des hyperparamètres, mettre `concepts_validation` à 200 dans la
configuration : 200 concepts d'entraînement sont alors mis de côté et la meilleure epoch est choisie
sur eux.

## Différences volontaires avec le code des auteurs

| Point | Code des auteurs | Ici |
|---|---|---|
| Sortie de l'attention | garde le mot du sujet et perd le dernier canal | garde les 63 canaux |
| Indice du sujet | sub-10 hors de la table, vecteur par défaut | sub-01 → 0 … sub-10 → 9 |
| Choix de l'epoch | meilleure epoch **sur le test** | dernière epoch (ou validation) |
| Images pour CLIP | transformation d'entraînement (aléatoire) | transformation d'évaluation |
| Texte du concept | `air_conditioner` | `air conditioner` |
| Évaluation | essais moyennés seulement | moyennés et essai unique |

## Lancer sur le serveur

1. Ouvrir `notebooks/atm_deploiement.ipynb` dans VS Code, avec le noyau du serveur.
2. Exécuter les cellules dans l'ordre. Chaque cellule indique ce qu'on doit voir.
3. Les cellules de calcul (données, features, entraînement) ne lancent rien tant que `LANCER = False`.

Les calculs tournent en arrière-plan et survivent à la fermeture de VS Code. Si l'instance s'arrête,
relancer la même cellule : l'entraînement reprend à la dernière epoch terminée (fichier `dernier.pt`).

Résultats dans `models/atm/<nom du calcul>/` (dossier non versionné) :
`resume.json` (tous les sujets), `<sujet>/final.json`, `<sujet>/historique.jsonl` (une ligne par epoch).

## Tests

Sur le PC (CPU, données factices) ou sur le serveur (cellule 4 du notebook) :

```
python -m pytest
```

## État d'avancement

- [x] Données, vecteurs CLIP, modèle, entraînement avec reprise, évaluation, notebook de déploiement
- [x] Tests locaux sur CPU
- [ ] Premier entraînement sur le serveur (sub-01)
- [ ] Les 10 sujets, comparaison avec les chiffres de l'article
