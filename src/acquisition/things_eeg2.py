"""Téléchargement, conversion et lecture de THINGS-EEG2.

On utilise la version prétraitée de THINGS-EEG2 (Gifford et al., 2022) diffusée sur
Hugging Face (jeu « LidongYang/EEG_Image_decode ») : 10 sujets, 63 canaux, 250 Hz,
fenêtre de 1 s après l'apparition de l'image. C'est la version utilisée par NICE et ATM.

Chaque fichier source (un dictionnaire Python sérialisé, en float64) est téléchargé,
converti en tableau numpy simple, puis supprimé. Le tableau converti est stocké en
float16 si l'erreur d'arrondi reste négligeable (sinon en float32) : on divise ainsi
l'espace disque par 4 et on peut le lire sans tout charger en mémoire (mmap).

Organisation sur disque après préparation :

    <racine>/eeg/sub-01/train.npy    (16540, 4, 63, 250)  images × répétitions × canaux × temps
    <racine>/eeg/sub-01/train.json   description du tableau (type, canaux, temps, provenance)
    <racine>/eeg/sub-01/test.npy     (200, 80, 63, 250)
    <racine>/eeg/sub-01/test.json
    <racine>/images/training_images/<concept>/<image>.jpg   1654 concepts × 10 images
    <racine>/images/test_images/<concept>/<image>.jpg       200 concepts × 1 image

L'essai i de train.npy correspond à la i-ème image de training_images, concepts et
fichiers triés par ordre alphabétique (même chose pour le test).

Usage (relançable : ce qui est déjà prêt est sauté) :

    python -m src.acquisition.things_eeg2 --racine ~/datasets/things-eeg2 --sujets sub-01
    python -m src.acquisition.things_eeg2 --racine ~/datasets/things-eeg2 --sujets tous
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Callable

import numpy as np

HF_DEPOT = "LidongYang/EEG_Image_decode"
SUJETS = [f"sub-{i:02d}" for i in range(1, 11)]
PARTIES = ("test", "train")  # le test d'abord : plus petit, il valide la chaîne plus vite
FICHIERS_SOURCE = {"train": "preprocessed_eeg_training.npy", "test": "preprocessed_eeg_test.npy"}
ARCHIVE_IMAGES = "images_set.tar.gz"
DOSSIERS_IMAGES = ("training_images", "test_images")
EXTENSIONS_IMAGES = (".jpg", ".jpeg", ".png")
TOLERANCE_FLOAT16 = 1e-3       # erreur relative maximale acceptée pour stocker en float16
ESPACE_LIBRE_MIN_GO = 20       # marge demandée avant de télécharger un fichier EEG

Telechargeur = Callable[[str, Path], Path]


def journal(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


# --------------------------------------------------------------------------- lecture

def lire_fichier_source(chemin: Path) -> tuple[np.ndarray, np.ndarray | None, list[str] | None]:
    """Lit un fichier EEG prétraité et renvoie (données, temps, noms des canaux).

    Accepte un dictionnaire sérialisé par pickle (format diffusé), un dictionnaire
    sauvé avec np.save, ou un tableau numpy simple.
    """
    contenu = np.load(chemin, allow_pickle=True)
    if isinstance(contenu, np.ndarray) and contenu.dtype == object and contenu.ndim == 0:
        contenu = contenu.item()
    if isinstance(contenu, dict):
        temps = contenu.get("times")
        canaux = contenu.get("ch_names")
        return (np.asarray(contenu["preprocessed_eeg_data"]),
                None if temps is None else np.asarray(temps, dtype=np.float64),
                None if canaux is None else [str(c) for c in canaux])
    return np.asarray(contenu), None, None


def erreur_float16(donnees: np.ndarray, n_essais: int = 64) -> float:
    """Erreur relative (norme 2) due au passage en float16, sur les premiers essais."""
    echantillon = np.asarray(donnees[:n_essais], dtype=np.float64)
    norme = np.linalg.norm(echantillon)
    if norme == 0:
        return 0.0
    if np.abs(echantillon).max() >= np.finfo(np.float16).max:
        return float("inf")
    arrondi = echantillon.astype(np.float16).astype(np.float64)
    return float(np.linalg.norm(echantillon - arrondi) / norme)


def chemin_eeg(racine: Path, sujet: str, partie: str) -> Path:
    return Path(racine) / "eeg" / sujet / f"{partie}.npy"


def eeg_pret(racine: Path, sujet: str, partie: str) -> bool:
    npy = chemin_eeg(racine, sujet, partie)
    return npy.exists() and npy.with_suffix(".json").exists()


def lire_description(racine: Path, sujet: str, partie: str) -> dict:
    return json.loads(chemin_eeg(racine, sujet, partie).with_suffix(".json").read_text(encoding="utf-8"))


def charger_eeg(racine: Path, sujet: str, partie: str, en_memoire: bool = False) -> np.ndarray:
    """Tableau (images, répétitions, canaux, temps). Par défaut lu à la demande (mmap)."""
    tableau = np.load(chemin_eeg(racine, sujet, partie), mmap_mode="r")
    return np.ascontiguousarray(tableau) if en_memoire else tableau


# --------------------------------------------------------------------------- conversion

def convertir_eeg(source: Path, destination: Path, provenance: str) -> dict:
    """Convertit un fichier source en .npy simple + description .json (écriture atomique)."""
    debut = time.time()
    donnees, temps, canaux = lire_fichier_source(source)
    if donnees.ndim != 4:
        raise ValueError(f"{source.name} : 4 dimensions attendues "
                         f"(images, répétitions, canaux, temps), forme lue {donnees.shape}")
    erreur = erreur_float16(donnees)
    dtype = np.float16 if erreur <= TOLERANCE_FLOAT16 else np.float32

    n_temps = donnees.shape[-1]
    note_temps = None
    if temps is not None and len(temps) != n_temps:
        # Le fichier diffusé garde l'axe des temps complet (avec la ligne de base),
        # alors que les données sont déjà coupées : on garde les derniers instants.
        note_temps = f"axe des temps de {len(temps)} points ramené aux {n_temps} derniers"
        temps = temps[-n_temps:]
    if canaux is not None and len(canaux) != donnees.shape[2]:
        raise ValueError(f"{len(canaux)} noms de canaux pour {donnees.shape[2]} canaux")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporaire = destination.with_name(destination.stem + ".partiel.npy")
    sortie = np.lib.format.open_memmap(temporaire, mode="w+", dtype=dtype, shape=donnees.shape)
    for i in range(0, donnees.shape[0], 256):
        sortie[i:i + 256] = donnees[i:i + 256]
    sortie.flush()
    del sortie
    os.replace(temporaire, destination)

    description = {
        "forme": list(donnees.shape),
        "axes": ["images", "repetitions", "canaux", "temps"],
        "type": np.dtype(dtype).name,
        "erreur_relative_float16": erreur,
        "canaux": canaux,
        "temps_s": None if temps is None else [round(float(t), 6) for t in temps],
        "frequence_hz": None if temps is None or len(temps) < 2
        else round(1.0 / float(np.median(np.diff(temps))), 3),
        "note_temps": note_temps,
        "provenance": provenance,
        "date_conversion": datetime.now().isoformat(timespec="seconds"),
        "duree_conversion_s": round(time.time() - debut, 1),
    }
    temporaire_json = destination.with_suffix(".json.partiel")
    temporaire_json.write_text(json.dumps(description, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporaire_json, destination.with_suffix(".json"))
    return description


# --------------------------------------------------------------------------- téléchargement

def telecharger_hf(nom_fichier: str, dossier: Path) -> Path:
    """Télécharge un fichier du jeu Hugging Face dans `dossier` et renvoie son chemin."""
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=HF_DEPOT, filename=nom_fichier,
                                repo_type="dataset", local_dir=dossier))


def verifier_espace(dossier: Path, minimum_go: float = ESPACE_LIBRE_MIN_GO) -> None:
    libre = shutil.disk_usage(dossier).free / 1e9
    if libre < minimum_go:
        raise RuntimeError(f"Seulement {libre:.0f} Go libres dans {dossier} "
                           f"(au moins {minimum_go} Go demandés) : rien n'est téléchargé.")


def preparer_sujet(racine: Path, sujet: str, telecharger: Telechargeur = telecharger_hf) -> None:
    racine = Path(racine)
    tampon = racine / "_telechargement"
    for partie in PARTIES:
        if eeg_pret(racine, sujet, partie):
            journal(f"{sujet} {partie} : déjà prêt")
            continue
        tampon.mkdir(parents=True, exist_ok=True)
        verifier_espace(tampon)
        nom = f"Preprocessed_data_250Hz/{sujet}/{FICHIERS_SOURCE[partie]}"
        journal(f"{sujet} {partie} : téléchargement de {nom}")
        debut = time.time()
        source = telecharger(nom, tampon)
        taille = source.stat().st_size / 1e9
        journal(f"{sujet} {partie} : {taille:.1f} Go téléchargés en {time.time() - debut:.0f} s, conversion")
        description = convertir_eeg(source, chemin_eeg(racine, sujet, partie),
                                    provenance=f"huggingface:{HF_DEPOT}/{nom}")
        source.unlink()
        journal(f"{sujet} {partie} : prêt, forme {tuple(description['forme'])}, "
                f"stocké en {description['type']} "
                f"(erreur relative {description['erreur_relative_float16']:.1e})")
    shutil.rmtree(tampon, ignore_errors=True)


# --------------------------------------------------------------------------- images

def lister_images(dossier: Path) -> tuple[list[str], list[Path]]:
    """Concepts (dossiers) et fichiers images, triés comme l'ordre des essais EEG."""
    concepts, fichiers = [], []
    for dossier_concept in sorted(p for p in Path(dossier).iterdir() if p.is_dir()):
        images = sorted(p for p in dossier_concept.iterdir()
                        if p.suffix.lower() in EXTENSIONS_IMAGES)
        concepts.append(dossier_concept.name)
        fichiers.extend(images)
    return concepts, fichiers


def nom_concept(dossier_concept: str) -> str:
    """« 00002_air_conditioner » → « air conditioner »."""
    _, _, nom = dossier_concept.partition("_")
    return (nom or dossier_concept).replace("_", " ")


def images_pretes(racine: Path) -> bool:
    dossier = Path(racine) / "images"
    attendu = {"training_images": (1654, 16540), "test_images": (200, 200)}
    for nom, (n_concepts, n_images) in attendu.items():
        if not (dossier / nom).is_dir():
            return False
        concepts, fichiers = lister_images(dossier / nom)
        if (len(concepts), len(fichiers)) != (n_concepts, n_images):
            return False
    return True


def extraire_images(archive: Path, destination: Path) -> int:
    """Extrait training_images/ et test_images/ de l'archive, quel que soit le préfixe."""
    n = 0
    with tarfile.open(archive, "r:*") as tar:
        for membre in tar:
            if not membre.isfile():
                continue
            parties = PurePosixPath(membre.name).parts
            debut = next((i for i, p in enumerate(parties) if p in DOSSIERS_IMAGES), None)
            if debut is None or ".." in parties or Path(parties[-1]).name.startswith("._"):
                continue
            cible = destination.joinpath(*parties[debut:])
            cible.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(membre) as entree, open(cible, "wb") as sortie:
                shutil.copyfileobj(entree, sortie)
            n += 1
    return n


def preparer_images(racine: Path, telecharger: Telechargeur = telecharger_hf) -> None:
    racine = Path(racine)
    if images_pretes(racine):
        journal("images : déjà prêtes")
        return
    tampon = racine / "_telechargement"
    tampon.mkdir(parents=True, exist_ok=True)
    verifier_espace(tampon, minimum_go=5)
    journal(f"images : téléchargement de {ARCHIVE_IMAGES}")
    archive = telecharger(ARCHIVE_IMAGES, tampon)
    journal(f"images : extraction ({archive.stat().st_size / 1e9:.1f} Go)")
    n = extraire_images(archive, racine / "images")
    archive.unlink()
    shutil.rmtree(tampon, ignore_errors=True)
    if not images_pretes(racine):
        raise RuntimeError("Images extraites mais nombre inattendu de concepts ou d'images : "
                           f"voir {racine / 'images'}")
    journal(f"images : prêtes ({n} fichiers)")


# --------------------------------------------------------------------------- ligne de commande

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prépare THINGS-EEG2 (EEG prétraité + images).")
    parser.add_argument("--racine", type=Path, required=True,
                        help="dossier des données, par ex. ~/datasets/things-eeg2")
    parser.add_argument("--sujets", nargs="+", default=["sub-01"],
                        help="sujets à préparer (sub-01 … sub-10) ou « tous »")
    parser.add_argument("--sans-images", action="store_true", help="ne pas préparer les images")
    args = parser.parse_args(argv)

    sujets = SUJETS if args.sujets == ["tous"] else args.sujets
    inconnus = sorted(set(sujets) - set(SUJETS))
    if inconnus:
        parser.error(f"sujets inconnus : {', '.join(inconnus)}")
    racine = args.racine.expanduser()
    racine.mkdir(parents=True, exist_ok=True)

    journal(f"[démarrage] préparation de THINGS-EEG2 dans {racine} : {', '.join(sujets)}"
            + ("" if args.sans_images else " + images"))
    if not args.sans_images:
        preparer_images(racine)
    for sujet in sujets:
        preparer_sujet(racine, sujet)
    journal("[terminé] données prêtes")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
