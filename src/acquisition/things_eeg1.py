"""Préparation de THINGS-EEG1 (Grootswagers et al., 2022) à partir des données de l'équipe.

Point de départ : les enregistrements déjà prétraités de la branche `kaboudi-preprocessing`
(16 personnes, 62 canaux, 250 Hz, filtre 0,1-40 Hz, référence moyenne). Pour chaque personne :
    <sujet>_preprocessed_raw.fif   le signal continu
    <sujet>_metadata.csv           une ligne par image affichée (instant, image, essai gardé ou non)

Ce module télécharge ces deux fichiers, découpe un essai par image (-100 à +500 ms, 151 points),
puis supprime le signal continu. On écarte les essais rejetés pour artefact (`epoch_kept`) et les
images cibles (`istarget`), qui servaient seulement à vérifier l'attention.

Chaque canal est ensuite centré et réduit avec la moyenne et l'écart-type des essais
d'entraînement de la même personne : l'amplitude du signal varie beaucoup d'une personne à l'autre.

Différences avec THINGS-EEG2 (voir aussi docs/atm_things_eeg1.md) :
- chaque image d'entraînement est vue une seule fois, chaque image de test au plus 12 fois ;
- le nombre d'essais varie d'une personne à l'autre : chaque essai garde l'indice de son image ;
- les 200 images de test sont nouvelles, mais leurs concepts font partie des 1 854 concepts
  d'entraînement. C'est l'entraînement qui les retire (voir src/training/donnees.py).

Organisation sur disque après préparation :

    <racine>/images.json                    images et concepts, dans l'ordre des indices
    <racine>/eeg/sub-02/train.npy           (essais, 62, 151)
    <racine>/eeg/sub-02/train_images.npy    (essais,) indice de l'image vue
    <racine>/eeg/sub-02/train.json          description
    <racine>/eeg/sub-02/test.npy, test_images.npy, test.json
    <racine>/object_images/<concept>/<image>.jpg    archive THINGS, à extraire soi-même

Usage (relançable : ce qui est déjà prêt est sauté) :

    python -m src.acquisition.things_eeg1 --racine ~/datasets/things-eeg1 --sujets tous
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from src.acquisition.things_eeg2 import (TOLERANCE_FLOAT16, chemin_eeg, eeg_pret, erreur_float16,
                                         journal, verifier_espace)

SUJETS = [f"sub-{i:02d}" for i in (2, 3, 4, 5, 7, 8, 9, 10, 14, 16, 21, 22, 24, 26, 28, 30)]
IMAGES_PAR_CONCEPT = 12
FREQUENCE_HZ = 250.0
AVANT, APRES = 25, 125                 # points avant et après l'apparition de l'image (-100 à +500 ms)
DOSSIER_IMAGES = "object_images"       # nom du dossier dans l'archive THINGS

# Version figée des données de l'équipe : le résultat ne change pas si la branche évolue.
COMMIT_SOURCE = "3c053022c12f05cb4b88b00cb21c38e7d2162fa2"
_CHEMIN = f"Ines-brhm/EEG-Decoding/{COMMIT_SOURCE}/preprocessing_THINGS_EEG1/data"
URL_TEXTE = f"https://raw.githubusercontent.com/{_CHEMIN}"            # csv, et empreintes des .fif
URL_LFS = f"https://media.githubusercontent.com/media/{_CHEMIN}"      # contenu des .fif (Git LFS)

Telechargeur = Callable[[str, Path], Path]


# --------------------------------------------------------------------------- téléchargement

def lire_empreinte_lfs(texte: str) -> tuple[str, int]:
    """(sha256, taille) annoncés par le fichier pointeur de Git LFS."""
    champs = dict(ligne.split(" ", 1) for ligne in texte.strip().splitlines())
    return champs["oid"].removeprefix("sha256:"), int(champs["size"])


def telecharger_equipe(nom: str, dossier: Path) -> Path:
    """Télécharge un fichier de la branche de l'équipe ; les .fif sont vérifiés (sha256)."""
    cible = Path(dossier) / nom
    if not nom.endswith(".fif"):
        with urllib.request.urlopen(f"{URL_TEXTE}/{nom}", timeout=60) as reponse:
            cible.write_bytes(reponse.read())
        return cible
    with urllib.request.urlopen(f"{URL_TEXTE}/{nom}", timeout=60) as reponse:
        attendu, taille = lire_empreinte_lfs(reponse.read().decode("utf-8"))
    empreinte = hashlib.sha256()
    with urllib.request.urlopen(f"{URL_LFS}/{nom}", timeout=60) as reponse, open(cible, "wb") as sortie:
        while morceau := reponse.read(1 << 20):
            empreinte.update(morceau)
            sortie.write(morceau)
    if empreinte.hexdigest() != attendu:
        obtenue = cible.stat().st_size
        cible.unlink()
        raise RuntimeError(f"{nom} : fichier reçu incorrect ({obtenue} octets reçus, {taille} attendus). "
                           "Le quota de téléchargement Git LFS du dépôt est peut-être épuisé.")
    return cible


# --------------------------------------------------------------------------- liste des images

def lire_essais(chemin: Path) -> list[dict]:
    with open(chemin, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def image_de(essai: dict) -> str:
    """« stimuli\\tomato\\tomato_13n.jpg » → « tomato/tomato_13n.jpg »."""
    return "/".join(essai["stim"].replace("\\", "/").split("/")[-2:])


def est_test(essai: dict) -> bool:
    return int(essai["isteststim"]) == 1


def lister_images_eeg1(essais: list[dict]) -> dict:
    """Images d'entraînement et de test, triées : la position dans la liste sert d'indice.

    Les images d'un même concept se suivent : concept = indice // images_par_concept.
    """
    train = sorted({image_de(e) for e in essais if not est_test(e)}, key=lambda c: tuple(c.split("/")))
    test = sorted({image_de(e) for e in essais if est_test(e)}, key=lambda c: tuple(c.split("/")))
    concepts = sorted({c.split("/")[0] for c in train})
    par_concept = len(train) // len(concepts)
    if [c.split("/")[0] for c in train] != [c for c in concepts for _ in range(par_concept)]:
        raise ValueError("Tous les concepts d'entraînement doivent avoir le même nombre d'images")
    return {"train": train, "test": test, "train_concepts": concepts,
            "test_concepts": [c.split("/")[0] for c in test], "images_par_concept": par_concept}


def lire_images(racine: Path) -> dict:
    return json.loads((Path(racine) / "images.json").read_text(encoding="utf-8"))


def images_extraites(racine: Path) -> bool:
    """Toutes les images nécessaires sont-elles dans <racine>/object_images/ ?"""
    racine = Path(racine)
    if not (racine / "images.json").exists():
        return False
    images = lire_images(racine)
    presentes = {f"{d.name}/{f.name}" for d in (racine / DOSSIER_IMAGES).glob("*") if d.is_dir()
                 for f in d.iterdir()}
    return set(images["train"] + images["test"]) <= presentes


# --------------------------------------------------------------------------- découpage

def lire_signal(chemin: Path) -> tuple[np.ndarray, list[str]]:
    """Signal continu (canaux, temps) en microvolts, et noms des canaux."""
    import mne

    brut = mne.io.read_raw_fif(chemin, preload=True, verbose="ERROR")
    if brut.info["sfreq"] != FREQUENCE_HZ:
        raise ValueError(f"{chemin.name} : {brut.info['sfreq']} Hz au lieu de {FREQUENCE_HZ}")
    return brut.get_data().astype(np.float32) * 1e6, list(brut.ch_names)


def decouper(signal: np.ndarray, instants: np.ndarray) -> np.ndarray:
    """Un essai (canaux, 151 points) par instant, moins la moyenne de -100 à 0 ms.

    Même résultat que mne.Epochs(tmin=-0.1, tmax=0.5, baseline=(-0.1, 0)).
    """
    if len(instants) and (instants.min() < AVANT or instants.max() + APRES >= signal.shape[1]):
        raise ValueError("Une image est trop proche du début ou de la fin de l'enregistrement")
    essais = np.empty((len(instants), signal.shape[0], AVANT + APRES + 1), dtype=np.float32)
    for i, s in enumerate(instants):
        essai = signal[:, s - AVANT:s + APRES + 1]
        essais[i] = essai - essai[:, :AVANT + 1].mean(axis=1, keepdims=True)
    return essais


def ecrire_partie(racine: Path, sujet: str, partie: str, essais: np.ndarray, images: np.ndarray,
                  infos: dict) -> dict:
    """Écrit train.npy ou test.npy ; la description .json, écrite en dernier, marque la partie prête."""
    destination = chemin_eeg(racine, sujet, partie)
    destination.parent.mkdir(parents=True, exist_ok=True)
    erreur = erreur_float16(essais, n_essais=2000)
    dtype = np.float16 if erreur <= TOLERANCE_FLOAT16 else np.float32
    for chemin, tableau in ((destination, essais.astype(dtype)),
                            (destination.with_name(f"{partie}_images.npy"), images)):
        temporaire = chemin.with_name(chemin.stem + ".partiel.npy")
        np.save(temporaire, tableau)
        os.replace(temporaire, chemin)
    description = {"forme": list(essais.shape), "axes": ["essais", "canaux", "temps"],
                   "type": np.dtype(dtype).name, "erreur_relative_float16": erreur,
                   "frequence_hz": FREQUENCE_HZ, "temps_s": [-AVANT / FREQUENCE_HZ, APRES / FREQUENCE_HZ],
                   **infos, "date_conversion": datetime.now().isoformat(timespec="seconds")}
    temporaire = destination.with_suffix(".json.partiel")
    temporaire.write_text(json.dumps(description, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporaire, destination.with_suffix(".json"))
    return description


def convertir_sujet(racine: Path, sujet: str, fif: Path, csv_essais: Path) -> dict[str, dict]:
    essais = lire_essais(csv_essais)
    images = lister_images_eeg1(essais)
    chemin_images = Path(racine) / "images.json"
    if not chemin_images.exists():
        chemin_images.write_text(json.dumps(images, ensure_ascii=False), encoding="utf-8")
    elif lire_images(racine) != images:
        raise ValueError(f"{sujet} : images différentes de celles des autres personnes")

    signal, canaux = lire_signal(fif)
    resultat, moyenne, ecart = {}, None, None
    for partie in ("train", "test"):          # l'entraînement d'abord : il fixe la normalisation
        gardes = [e for e in essais if est_test(e) == (partie == "test")
                  and e["epoch_kept"] == "True" and int(e["istarget"]) == 0]
        indice = {nom: i for i, nom in enumerate(images[partie])}
        x = decouper(signal, np.array([int(e["eeg_sample"]) for e in gardes]))
        if moyenne is None:
            moyenne = x.mean(axis=(0, 2), dtype=np.float64)
            ecart = x.std(axis=(0, 2), dtype=np.float64)
            if not (ecart > 0).all():
                raise ValueError(f"{sujet} : canal sans signal")
        x = ((x - moyenne[None, :, None]) / ecart[None, :, None]).astype(np.float32)
        resultat[partie] = ecrire_partie(
            racine, sujet, partie, x, np.array([indice[image_de(e)] for e in gardes], dtype=np.int64),
            {"canaux": canaux, "moyenne_uv": moyenne.round(6).tolist(), "ecart_type_uv": ecart.round(6).tolist(),
             "provenance": f"branche kaboudi-preprocessing, commit {COMMIT_SOURCE[:7]}"})
    return resultat


def charger_essais(racine: Path, sujet: str, partie: str) -> tuple[np.ndarray, np.ndarray]:
    """(essais lus à la demande, indice de l'image de chaque essai)."""
    chemin = chemin_eeg(racine, sujet, partie)
    return np.load(chemin, mmap_mode="r"), np.load(chemin.with_name(f"{partie}_images.npy"))


def preparer_sujet(racine: Path, sujet: str, telecharger: Telechargeur = telecharger_equipe) -> None:
    racine = Path(racine)
    if eeg_pret(racine, sujet, "train") and eeg_pret(racine, sujet, "test"):
        journal(f"{sujet} : déjà prêt")
        return
    tampon = racine / "_telechargement"
    tampon.mkdir(parents=True, exist_ok=True)
    verifier_espace(tampon, minimum_go=5)
    debut = time.time()
    csv_essais = telecharger(f"{sujet}_metadata.csv", tampon)
    fif = telecharger(f"{sujet}_preprocessed_raw.fif", tampon)
    journal(f"{sujet} : {fif.stat().st_size / 1e6:.0f} Mo téléchargés en {time.time() - debut:.0f} s, découpage")
    d = convertir_sujet(racine, sujet, fif, csv_essais)
    shutil.rmtree(tampon, ignore_errors=True)
    journal(f"{sujet} : prêt, entraînement {tuple(d['train']['forme'])}, test {tuple(d['test']['forme'])}, "
            f"stocké en {d['train']['type']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prépare THINGS-EEG1 à partir des données de l'équipe.")
    parser.add_argument("--racine", type=Path, required=True, help="par ex. ~/datasets/things-eeg1")
    parser.add_argument("--sujets", nargs="+", default=["sub-02"], help="sub-02 … sub-30, ou « tous »")
    args = parser.parse_args(argv)
    sujets = SUJETS if args.sujets == ["tous"] else args.sujets
    inconnus = sorted(set(sujets) - set(SUJETS))
    if inconnus:
        parser.error(f"sujets absents des données de l'équipe : {', '.join(inconnus)}")
    racine = args.racine.expanduser()
    racine.mkdir(parents=True, exist_ok=True)

    journal(f"[démarrage] préparation de THINGS-EEG1 dans {racine} : {', '.join(sujets)}")
    for sujet in sujets:
        preparer_sujet(racine, sujet)
    if not images_extraites(racine):
        journal(f"images absentes ou incomplètes : extraire l'archive THINGS dans {racine} "
                "(voir docs/atm_things_eeg1.md)")
    journal("[terminé] données prêtes")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
