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

Ce document porte sur THINGS-EEG2. Pour THINGS-EEG1 et le test sur une personne jamais vue, voir
[atm_things_eeg1.md](atm_things_eeg1.md).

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

| Étape | Module | Mémoire GPU | Durée mesurée sur le serveur (RTX 6000) |
|---|---|---|---|
| 1. Données | `src.acquisition.things_eeg2` | aucune | 3 min pour sub-01 et les images (10 Go téléchargés, 3,1 Go gardés) ; 20 min pour les 9 autres sujets (environ 93 Go téléchargés, 22 Go gardés) |
| 2. Vecteurs CLIP des images | `src.preprocessing.clip_features` | 2,3 Go | 3,5 min, une seule fois pour tous les sujets |
| 3. Entraînement + évaluation | `src.training.train_retrieval` | 1,7 Go | 18 min par sujet (40 epochs de 27 s) ; modèle commun aux 10 sujets : 2 h 47 (40 epochs d'environ 4 min) |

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

## Premiers résultats : sub-01

Calcul du 16 décembre 2026 sur le serveur, réglages de `configs/atm.json`, modèle de la 40e et
dernière epoch (choix fixé à l'avance).

| Retrouver l'image vue parmi… | top-1 | top-5 | top-1 au hasard |
|---|---|---|---|
| **200 images, 80 répétitions moyennées** | **23,0 %** | **48,5 %** | 0,5 % |
| 100 images | 31,9 % | 63,5 % | 1 % |
| 50 images | 41,6 % | 78,0 % | 2 % |
| 10 images | 67,9 % | 97,5 % | 10 % |
| 4 images | 84,6 % | – | 25 % |
| 2 images | 93,4 % | – | 50 % |
| 200 images, **un seul essai** | 5,6 % | 17,8 % | 0,5 % |

Ce qu'on en retient :

- **Bien au-dessus du hasard** : 46 fois le hasard en top-1 sur la tâche à 200 images.
- **Le modèle commence à sur-apprendre** : le top-1 de test plafonne entre 20 et 26 % dès
  l'epoch 14 environ, alors que la perte d'entraînement continue de baisser (2,01 à l'epoch 14,
  0,99 à l'epoch 40). Pour régler le nombre d'epochs sans regarder le test, utiliser
  `concepts_validation` (voir « Évaluation »).
- **Moyenner les répétitions compte beaucoup** : 23,0 % avec les 80 répétitions, 5,6 % sur un seul
  essai. À garder en tête pour le casque.
- **Un seul sujet** : les articles donnent des moyennes sur les 10 sujets, et ATM y choisit l'epoch
  sur le test. La comparaison viendra avec les 10 sujets.

## Un modèle commun aux 10 sujets (`--multi-sujets`)

Au lieu d'un modèle par personne, on entraîne **un seul modèle** sur les essais des 10 sujets
mélangés : 10 × 66 160 = 661 600 exemples par epoch. Chaque essai garde l'indice de son sujet, que
le modèle reçoit sous la forme du « mot du sujet » (étape 1 du modèle) : il peut ainsi apprendre ce
qui est commun à tous les cerveaux et ce qui est propre à chacun. Le modèle est ensuite testé sur les
200 images de test de **chaque** sujet, et on donne la moyenne et l'écart-type sur les 10.

```
python -m src.training.train_retrieval --config configs/atm.json --donnees ~/datasets/things-eeg2 \
    --sortie models/atm/multi-sujets --sujets tous --multi-sujets
```

- Mêmes réglages que le modèle par sujet (`configs/atm.json`) : seule la quantité de données change,
  ce qui permet de comparer les deux façons de faire.
- Les essais des 10 sujets sont gardés en mémoire vive : environ 21 Go (float16).
- Mesuré sur le serveur : environ 4 min par epoch (10 fois plus de données), 2 h 47 pour 40 epochs,
  1,7 Go de mémoire GPU.
- Les concepts de validation, s'il y en a, sont les mêmes pour tous les sujets.
- Résultats dans `models/atm/multi-sujets/` : `commun/final.json` (un bloc par sujet),
  `commun/historique.jsonl` (score de test de chaque sujet à chaque epoch) et `resume.json`.
- Un dossier de calcul ne mélange jamais les deux modes : le mode est noté dans son `config.json`.

## Résultats : modèle commun aux 10 sujets

Calcul du 16 au 17 décembre 2026 sur le serveur (code `84906c6`), réglages de `configs/atm.json`,
modèle de la 40e et dernière epoch (choix fixé à l'avance). Un seul modèle, testé sur les 200 images
de test de chaque sujet.

| Sujet | top-1 parmi 200 (80 répétitions moyennées) | top-5 | top-1 sur un seul essai | top-5 sur un seul essai |
|---|---|---|---|---|
| sub-01 | 21,5 % | 50,0 % | 7,3 % | 22,5 % |
| sub-02 | 23,5 % | 48,5 % | 7,0 % | 23,4 % |
| sub-03 | 21,0 % | 53,5 % | 9,0 % | 27,2 % |
| sub-04 | 29,5 % | 56,5 % | 8,9 % | 25,7 % |
| sub-05 | 15,0 % | 40,0 % | 5,7 % | 19,3 % |
| sub-06 | 18,5 % | 51,0 % | 8,7 % | 26,7 % |
| sub-07 | 25,5 % | 51,5 % | 9,8 % | 28,1 % |
| sub-08 | 30,0 % | 65,0 % | 12,7 % | 34,2 % |
| sub-09 | 21,5 % | 49,5 % | 6,3 % | 19,9 % |
| sub-10 | 28,0 % | 62,5 % | 11,4 % | 32,3 % |
| **Moyenne ± écart-type** | **23,4 % ± 4,6** | **52,8 % ± 6,8** | **8,7 % ± 2,1** | **25,9 % ± 4,6** |

Top-1 moyen sur les 10 sujets avec moins d'images candidates : 93,9 % parmi 2, 85,8 % parmi 4,
71,4 % parmi 10, 42,8 % parmi 50, 32,2 % parmi 100 (hasard : 50, 25, 10, 2 et 1 %).

Comparaison (top-1 et top-5 parmi 200, 80 répétitions moyennées) :

| | top-1 | top-5 |
|---|---|---|
| Nous : modèle commun, moyenne des 10 sujets | 23,4 % ± 4,6 | 52,8 % ± 6,8 |
| Nous : modèle commun, sub-01 | 21,5 % | 50,0 % |
| Nous : modèle propre à sub-01 (voir plus haut) | 23,0 % | 48,5 % |
| Article ATM : un modèle par sujet, epoch choisie sur le test | 28,6 % ± 6,4 | 58,5 % ± 9,0 |
| Article NICE : un modèle par sujet | 13,8 % | 39,5 % |

Ce qu'on en retient :

- **Un seul modèle fonctionne pour les 10 personnes** : 23,4 % en moyenne, soit 47 fois le hasard.
  C'est un peu en dessous de l'article ATM, qui entraîne un modèle par personne et choisit son epoch
  sur le test, et nettement au-dessus de NICE.
- **Les personnes sont très différentes** : de 15,0 % (sub-05) à 30,0 % (sub-08), comme dans les
  articles.
- **Sur sub-01, le modèle commun vaut le modèle propre à sub-01** : 21,5 % contre 23,0 % en top-1,
  soit 3 images d'écart sur 200. Avec 200 images de test, l'incertitude sur un score de cet ordre
  est d'environ 3 points : l'écart n'est pas significatif. Sur un seul essai, le modèle commun fait
  mieux (7,3 % contre 5,6 % en top-1, 22,5 % contre 17,8 % en top-5) : les essais des autres
  personnes semblent aider quand le signal est très bruité. À confirmer sur les autres sujets.
- **Moins de sur-apprentissage** : le top-1 de test moyen atteint 20 % vers l'epoch 9, puis se
  stabilise autour de 22-23 % à partir de l'epoch 20, sans redescendre. La perte d'entraînement
  reste à 2,80 à l'epoch 40 (contre 0,99 pour le modèle propre à sub-01) : avec 10 fois plus de
  données, le modèle ne les apprend plus par cœur. Un modèle plus grand pourrait en profiter
  (hypothèse à tester avec des concepts de validation).
- **Comparer vraiment « un modèle commun » et « un modèle par sujet »** demande d'entraîner aussi
  un modèle propre à chacun des 9 autres sujets (environ 2 h 45 de calcul).

## Lancer sur le serveur

1. Ouvrir `notebooks/atm_deploiement.ipynb` dans VS Code, avec le noyau du serveur. Si un nouveau
   noyau lancé depuis VS Code ne démarre pas, créer d'abord un notebook dans JupyterLab (navigateur)
   puis choisir son noyau dans VS Code : il apparaît avec le nom de ce notebook entre parenthèses.
2. Exécuter les cellules dans l'ordre. Chaque cellule indique ce qu'on doit voir.
3. Les cellules de calcul (données, features, entraînement) ne lancent rien tant que `LANCER = False`.

Les calculs tournent en arrière-plan et survivent à la fermeture de VS Code. Si l'instance s'arrête,
relancer la même cellule : l'entraînement reprend à la dernière epoch terminée (fichier `dernier.pt`).

Résultats dans `models/atm/<nom du calcul>/` (dossier non versionné) :
`resume.json` (tous les sujets), `<modèle>/final.json`, `<modèle>/historique.jsonl` (une ligne par epoch),
où `<modèle>` est le sujet, ou `commun` pour le modèle commun aux 10 sujets.

## Tests

Sur le PC (CPU, données factices) ou sur le serveur (cellule 4 du notebook) :

```
python -m pytest
```

## État d'avancement

- [x] Données, vecteurs CLIP, modèle, entraînement avec reprise, évaluation, notebook de déploiement
- [x] Tests locaux sur CPU
- [x] Premier entraînement sur le serveur (sub-01) : 23,0 % de top-1 parmi 200 images
- [x] Entraînement d'un modèle commun aux 10 sujets (`--multi-sujets`), testé sur CPU
- [x] Modèle commun sur le serveur (10 sujets) : 23,4 % ± 4,6 de top-1 parmi 200 images
- [ ] Un modèle par sujet pour les 10 sujets, pour comparer « commun » et « par sujet » sur tous
- [ ] Régler le nombre d'epochs sur des concepts de validation
- [ ] Modèle commun : essayer un modèle plus grand (la perte d'entraînement reste haute)
