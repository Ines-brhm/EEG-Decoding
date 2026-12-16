"""Jeux de données factices, minuscules, au format de THINGS-EEG2.

Les tests tournent sur CPU, sans réseau et sans GPU (sur le serveur : CUDA_VISIBLE_DEVICES="").
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.acquisition.things_eeg2 import chemin_eeg, convertir_eeg

N_CANAUX, N_TEMPS = 63, 250


def ecrire_source(chemin: Path, donnees: np.ndarray, n_temps_axe: int | None = None) -> Path:
    """Fichier au format diffusé : dictionnaire picklé, float64, axe des temps avec ligne de base."""
    n_temps = donnees.shape[-1]
    n_axe = n_temps_axe or n_temps
    temps = np.arange(n_axe) / 250.0 - (n_axe - n_temps) / 250.0
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "wb") as f:
        pickle.dump({"preprocessed_eeg_data": donnees.astype(np.float64),
                     "ch_names": [f"C{i}" for i in range(donnees.shape[2])],
                     "times": temps}, f, protocol=4)
    return chemin


def signaux(n_images: int, n_rep: int, graine: int, n_canaux: int = N_CANAUX,
            n_temps: int = N_TEMPS) -> np.ndarray:
    """EEG factice : un motif propre à chaque image + du bruit, pour qu'il y ait quelque chose à apprendre."""
    rng = np.random.default_rng(graine)
    motifs = rng.standard_normal((n_images, 1, n_canaux, n_temps))
    return motifs + 0.5 * rng.standard_normal((n_images, n_rep, n_canaux, n_temps))


def creer_images(dossier: Path, n_concepts: int, n_images: int, prefixe: str) -> None:
    for c in range(n_concepts):
        sous = dossier / f"{c + 1:05d}_{prefixe}_concept_{c}"
        sous.mkdir(parents=True, exist_ok=True)
        for i in range(n_images):
            Image.new("RGB", (8, 8), color=(c * 20 % 255, i * 30 % 255, 100)).save(sous / f"img_{i:02d}.jpg")


@pytest.fixture
def donnees_factices(tmp_path: Path) -> dict:
    """Racine préparée : 1 sujet, 6 concepts × 10 images × 4 répétitions, 5 images de test × 6 répétitions,
    + un fichier de features cohérent avec l'EEG (dimension 16)."""
    return preparer_racine(tmp_path, ["sub-01"])


@pytest.fixture
def donnees_deux_sujets(tmp_path: Path) -> dict:
    """Comme donnees_factices, avec un deuxième sujet (sub-02) aux signaux différents."""
    return preparer_racine(tmp_path, ["sub-01", "sub-02"])


def preparer_racine(tmp_path: Path, sujets: list[str]) -> dict:
    racine = tmp_path / "things-eeg2"
    n_concepts, par_concept, n_test, dim = 6, 10, 5, 16
    n_train = n_concepts * par_concept
    sources = tmp_path / "sources"
    for k, sujet in enumerate(sujets):
        for partie, donnees in (("train", signaux(n_train, 4, 1 + 10 * k)), ("test", signaux(n_test, 6, 2 + 10 * k))):
            source = ecrire_source(sources / sujet / f"{partie}.npy", donnees, n_temps_axe=N_TEMPS + 50)
            convertir_eeg(source, chemin_eeg(racine, sujet, partie), provenance="test")
    creer_images(racine / "images" / "training_images", n_concepts, par_concept, "train")
    creer_images(racine / "images" / "test_images", n_test, 1, "test")

    g = torch.Generator().manual_seed(0)

    def unitaires(n):
        x = torch.randn(n, dim, generator=g)
        return x / x.norm(dim=1, keepdim=True)

    features = {
        "train_img": unitaires(n_train), "test_img": unitaires(n_test),
        "train_txt": unitaires(n_concepts), "test_txt": unitaires(n_test),
        "train_fichiers": [], "test_fichiers": [], "train_concepts": [], "test_concepts": [],
        "modele": "factice", "poids": "factice", "prompt": "{}",
    }
    (racine / "features").mkdir(parents=True)
    torch.save(features, racine / "features" / "factice.pt")
    return {"racine": racine, "sujets": sujets, "n_concepts": n_concepts, "par_concept": par_concept,
            "n_test": n_test, "dim": dim}


CONFIG_MINI = {
    "description": "config minuscule pour les tests",
    "modele": {"n_sujets": 10, "d_model": 80, "n_tetes": 4, "n_couches": 1, "d_ff": 32, "dropout": 0.1,
               "n_filtres": 8, "noyau_temporel": 5, "pool_taille": 11, "pool_pas": 5,
               "dropout_conv": 0.1, "dropout_proj": 0.1},
    "entrainement": {"epochs": 2, "taille_lot": 16, "lr": 0.001, "poids_texte": 0.01, "graine": 0,
                     "concepts_validation": 0},
    "features": "factice.pt",
    "evaluation": {"k_parmi": [2, 4, 200], "tirages": 3, "graine": 0},
}
