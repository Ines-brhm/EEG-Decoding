"""Données d'entraînement et de test, dans un format commun à THINGS-EEG1 et THINGS-EEG2.

Un « jeu » sait charger une personne (`charger`) et dire combien d'essais d'entraînement elle
apporte (`n_essais_train`). `preparer_groupe` réunit ensuite plusieurs personnes dans un même
tableau. Le reste de l'entraînement ne dépend pas du jeu de données.

Validation : des concepts entiers sont mis de côté, les mêmes pour toutes les personnes.
- THINGS-EEG2 : une question par concept, l'EEG moyen (4 répétitions) de sa première image ;
- THINGS-EEG1 : chaque image n'est vue qu'une fois, donc une question par concept, l'EEG moyen
  de ses 12 images, à rapprocher de la moyenne de leurs vecteurs CLIP.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.acquisition import things_eeg1, things_eeg2
from src.models.atm import indice_sujet

NUMERO_COMMUN = 0     # numéro donné à tout le monde quand le modèle ne doit pas connaître la personne


@dataclass
class DonneesSujet:
    x_train: np.ndarray | None     # (N, canaux, temps), vidé une fois recopié dans le Groupe
    img_train: np.ndarray          # (N,) indice de l'image vue
    x_test_moyen: torch.Tensor     # (Q, canaux, temps) : moyenne des répétitions de chaque image
    cibles_test: np.ndarray        # (Q,) indice de l'image de test
    x_test: np.ndarray             # (M, canaux, temps) : tous les essais de test, un par un
    img_test: np.ndarray           # (M,) indice de l'image de test
    x_val_moyen: torch.Tensor | None = None
    cibles_val: np.ndarray | None = None    # position du concept dans Jeu.img_val


def moyennes_par_groupe(x: np.ndarray, groupes: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Moyenne des essais de chaque groupe présent, et numéros de ces groupes (triés)."""
    presents = np.unique(groupes)
    moyennes = np.stack([np.asarray(x[np.flatnonzero(groupes == g)], dtype=np.float32).mean(axis=0)
                         for g in presents])
    return torch.from_numpy(moyennes), presents


class JeuEEG2:
    nom = "things-eeg2"
    sujets = things_eeg2.SUJETS

    def __init__(self, racine: Path, features: dict, concepts_validation: int, graine: int):
        self.racine = Path(racine)
        n_images = len(features["train_img"])
        self.images_par_concept = n_images // len(features["train_txt"])
        self.img_val = None        # (V, 1) image à retrouver pour chaque concept de validation
        self.images = np.arange(n_images)
        if concepts_validation > 0:
            tirage = np.random.default_rng(graine).choice(len(features["train_txt"]), concepts_validation,
                                                          replace=False)
            self.img_val = np.sort(tirage)[:, None] * self.images_par_concept
            self.images = self.images[~np.isin(self.images // self.images_par_concept, tirage)]

    def _forme(self, sujet: str) -> tuple:
        return things_eeg2.charger_eeg(self.racine, sujet, "train").shape

    def n_essais_train(self, sujet: str) -> int:
        return len(self.images) * self._forme(sujet)[1]

    def charger(self, sujet: str) -> DonneesSujet:
        train = things_eeg2.charger_eeg(self.racine, sujet, "train")
        n_rep, n_canaux, n_temps = train.shape[1:]
        test = things_eeg2.charger_eeg(self.racine, sujet, "test")
        n_test, n_rep_test = test.shape[:2]
        d = DonneesSujet(
            x_train=np.asarray(train[self.images]).reshape(-1, n_canaux, n_temps),
            img_train=np.repeat(self.images, n_rep),
            x_test_moyen=torch.from_numpy(test.mean(axis=1, dtype=np.float32)),
            cibles_test=np.arange(n_test),
            x_test=test.reshape(n_test * n_rep_test, n_canaux, n_temps),
            img_test=np.repeat(np.arange(n_test), n_rep_test))
        if self.img_val is not None:
            d.x_val_moyen = torch.from_numpy(np.asarray(train[self.img_val[:, 0]], dtype=np.float32).mean(axis=1))
            d.cibles_val = np.arange(len(self.img_val))
        return d


class JeuEEG1:
    """Retire de l'entraînement les concepts des images de test, sinon ils ne seraient pas « jamais vus »."""
    nom = "things-eeg1"
    sujets = things_eeg1.SUJETS

    def __init__(self, racine: Path, features: dict, concepts_validation: int, graine: int):
        self.racine = Path(racine)
        concepts = features["train_concepts"]
        self.images_par_concept = len(features["train_img"]) // len(concepts)
        interdits = set(features["test_concepts"])
        libres = np.array([i for i, c in enumerate(concepts) if c not in interdits])
        self.concepts_val = np.sort(np.random.default_rng(graine).choice(libres, concepts_validation, replace=False))
        self.concepts_train = np.setdiff1d(libres, self.concepts_val)
        self.img_val = None        # (V, 12) images de chaque concept de validation
        if concepts_validation > 0:
            self.img_val = self.concepts_val[:, None] * self.images_par_concept + np.arange(self.images_par_concept)

    def _essais_train(self, sujet: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, images = things_eeg1.charger_essais(self.racine, sujet, "train")
        return x, images, np.flatnonzero(np.isin(images // self.images_par_concept, self.concepts_train))

    def n_essais_train(self, sujet: str) -> int:
        return len(self._essais_train(sujet)[2])

    def charger(self, sujet: str) -> DonneesSujet:
        x, images, gardes = self._essais_train(sujet)
        x_test, img_test = things_eeg1.charger_essais(self.racine, sujet, "test")
        x_moyen, cibles = moyennes_par_groupe(x_test, img_test)
        d = DonneesSujet(x_train=np.asarray(x[gardes]), img_train=images[gardes],
                         x_test_moyen=x_moyen, cibles_test=cibles, x_test=x_test, img_test=img_test)
        if self.img_val is not None:
            concepts = images // self.images_par_concept
            val = np.flatnonzero(np.isin(concepts, self.concepts_val))
            d.x_val_moyen, d.cibles_val = moyennes_par_groupe(
                np.asarray(x[val]), np.searchsorted(self.concepts_val, concepts[val]))
        return d


JEUX = {j.nom: j for j in (JeuEEG2, JeuEEG1)}


@dataclass
class Groupe:
    """Les essais d'entraînement d'une ou plusieurs personnes, réunis dans un même tableau."""
    x_train: np.ndarray            # (N, canaux, temps), toutes personnes confondues
    img_train: np.ndarray          # (N,) indice de l'image vue
    sujet_train: np.ndarray        # (N,) numéro de la personne reçu par le modèle
    tests: dict[str, DonneesSujet]          # personnes testées
    validations: dict[str, DonneesSujet]    # personnes de validation (vide sans validation)


def preparer_groupe(jeu, entrainement: list[str], tests: list[str], validations: list[str],
                    numero_commun: bool = False) -> Groupe:
    """Charge les personnes l'une après l'autre dans un tableau réservé à l'avance.

    La mémoire nécessaire reste celle du tableau final plus une personne. Une personne peut servir
    à l'entraînement et au test (essais différents), ou seulement au test (personne jamais vue).
    """
    tailles = [jeu.n_essais_train(s) for s in entrainement]
    total = sum(tailles)
    x, position = None, 0
    img = np.empty(total, dtype=np.int64)
    suj = np.empty(total, dtype=np.int64)
    charges: dict[str, DonneesSujet] = {}
    for sujet in dict.fromkeys([*entrainement, *validations, *tests]):
        d = jeu.charger(sujet)
        if sujet in entrainement:
            if x is None:
                x = np.empty((total, *d.x_train.shape[1:]), dtype=d.x_train.dtype)
            if d.x_train.shape[1:] != x.shape[1:]:
                raise ValueError(f"{sujet} : format d'EEG {d.x_train.shape[1:]} au lieu de {x.shape[1:]}")
            x = x.astype(np.result_type(x.dtype, d.x_train.dtype), copy=False)
            fin = position + len(d.x_train)
            x[position:fin] = d.x_train
            img[position:fin] = d.img_train
            suj[position:fin] = NUMERO_COMMUN if numero_commun else indice_sujet(sujet)
            position = fin
        d.x_train = None
        charges[sujet] = d
    return Groupe(x_train=x, img_train=img, sujet_train=suj,
                  tests={s: charges[s] for s in tests},
                  validations={s: charges[s] for s in validations} if jeu.img_val is not None else {})
