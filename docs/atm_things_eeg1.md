# ATM sur THINGS-EEG1

Même modèle et même principe que sur THINGS-EEG2 (voir [atm.md](atm.md)) : retrouver, parmi 200 images,
celle que la personne regardait. Ici, on utilise THINGS-EEG1, préparé par l'équipe, et on ajoute un test plus
exigeant : **une personne que le modèle n'a jamais vue**.

## Données

Point de départ : les enregistrements prétraités de la branche `kaboudi-preprocessing` (16 personnes,
62 canaux, 250 Hz, filtre 0,1-40 Hz, référence moyenne, essais de plus de 150 µV rejetés).
`src/acquisition/things_eeg1.py` les télécharge (version figée, contenu vérifié), découpe un essai de -100 à
+500 ms par image et centre-réduit chaque canal pour chaque personne.

| | THINGS-EEG1 | THINGS-EEG2 |
|---|---|---|
| Personnes | 16 | 10 |
| Essai | 62 canaux × 151 points (0,6 s) | 63 canaux × 250 points (1 s) |
| Une nouvelle image toutes les | 100 ms | 200 ms |
| Images d'entraînement | 22 248, vues **1 fois** | 16 540, vues 4 fois |
| Images de test | 200, vues 12 fois (10 en moyenne après rejet) | 200, vues 80 fois |

Il faut s'attendre à des scores plus bas que sur THINGS-EEG2 : les images défilent deux fois plus vite et la
moyenne de test porte sur 10 essais au lieu de 80. **Les deux jeux ne se comparent pas directement.**

## Protocole

**Les concepts du test sont retirés de l'entraînement.** Les 200 images de test sont nouvelles, mais leurs
200 concepts font tous partie des 1 854 concepts d'entraînement (par exemple, `tomato_13n.jpg` est dans le
test et 12 autres tomates dans l'entraînement). Dans la table des essais, cela ne se voit pas : la colonne
`object` vaut `-1` pour le test, il faut lire le concept dans `stim`. Sans ce retrait, le modèle pourrait
répondre en reconnaissant un concept déjà appris.

**L'epoch est choisie sans regarder le test.** 100 autres concepts sont mis de côté pour la validation. Chaque
image n'étant vue qu'une fois, on moyenne l'EEG des 12 images d'un concept et on cherche ce concept parmi les
100. On garde l'epoch qui a le meilleur top-5. Il reste 1 554 concepts pour l'entraînement.

**Trois façons d'entraîner :**

| Mode | Question posée | Modèles | Essais par epoch | Durée estimée |
|---|---|---|---|---|
| `--inter-sujets` | Le modèle marche-t-il sur une **personne jamais vue** ? | 16 | 204 000 | ~50 min par modèle, ~14 h en tout |
| `--multi-sujets` | Un seul modèle convient-il aux 16 personnes ? | 1 | 251 000 | ~1 h |
| (par défaut) | Que donne un modèle propre à chaque personne ? | 16 | 10 000 à 18 000 | ~1 h en tout |

Durées calculées avec la vitesse mesurée sur THINGS-EEG2 (2 640 essais par seconde, 40 epochs), à confirmer.

### Personne jamais vue (`--inter-sujets`)

Pour chaque personne : 13 personnes servent à l'entraînement, 2 à choisir l'epoch, et la dernière au test.
On recommence 16 fois, pour que chacune soit testée une fois. Le score final est la moyenne des 16.

- C'est le test le plus proche de l'usage visé : le modèle ne connaît ni la personne, ni les images, ni leurs
  concepts.
- C'est aussi un résultat plus solide : il repose sur 16 modèles, et l'écart-type montre à quel point il
  dépend de la personne.
- Le modèle ne reçoit pas le numéro de la personne, qui n'aurait aucun sens pour quelqu'un de nouveau.
- L'EEG de la personne testée est centré-réduit avec ses propres essais, sans utiliser les images vues. En
  usage réel, il faudrait donc un court enregistrement avant de commencer.

## Lancer

Sur le serveur : `notebooks/atm_eeg1_deploiement.ipynb`. Les images THINGS sont à extraire soi-même (archive
officielle protégée par un mot de passe, cellule 5 bis).

```
python -m src.acquisition.things_eeg1 --racine ~/datasets/things-eeg1 --sujets tous
python -m src.preprocessing.clip_features --racine ~/datasets/things-eeg1 --jeu things-eeg1
python -m src.training.train_retrieval --config configs/atm_eeg1.json --donnees ~/datasets/things-eeg1 \
    --sortie models/atm/eeg1-inter-sujets --sujets tous --inter-sujets
```

Ajouter `--sujets-testes sub-02` pour un premier essai sur une seule personne. Relancer ensuite sans cette
option complète les 15 autres sans refaire la première.

## État d'avancement

- [x] Préparation des données, vecteurs CLIP, trois modes d'entraînement, notebook
- [x] Tests locaux sur données factices ; découpage identique à celui de MNE
- [ ] Données et vecteurs CLIP sur le serveur
- [ ] Premier essai « personne jamais vue » sur sub-02
- [ ] Les 16 personnes, et comparaison avec le modèle commun
