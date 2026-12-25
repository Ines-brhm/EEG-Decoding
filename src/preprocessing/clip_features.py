"""Embeddings CLIP des images de THINGS-EEG2 ou THINGS-EEG1 et des noms de leurs concepts.

Ce sont les cibles de l'apprentissage contrastif : l'encodeur EEG apprend à produire,
pour chaque essai, un vecteur proche de l'embedding CLIP de l'image vue.

Par défaut, on utilise le même modèle CLIP qu'ATM (OpenCLIP ViT-H-14, poids
laion2b_s32b_b79k, vecteurs de dimension 1024). Les images passent par la transformation
d'évaluation de CLIP (redimensionnement + recadrage central, sans augmentation).
Le texte associé à chaque concept est « This picture is <concept> ».

Fichier produit : <racine>/features/clip_<modele>_<poids>.pt, un dictionnaire contenant
    train_img (16540, D), test_img (200, D)   un vecteur par image, normalisé (norme 1)
    train_txt (1654, D),  test_txt (200, D)   un vecteur par concept, normalisé
    train_fichiers, test_fichiers             chemins des images, relatifs au dossier des images
    train_concepts, test_concepts             noms des dossiers de concepts
    modele, poids, prompt                     pour savoir d'où viennent les vecteurs

THINGS-EEG1 : 22 248 images d'entraînement (1 854 concepts × 12) et 200 de test.

Usage :
    python -m src.preprocessing.clip_features --racine ~/datasets/things-eeg2
    python -m src.preprocessing.clip_features --racine ~/datasets/things-eeg1 --jeu things-eeg1
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Protocol, Sequence

import torch

from src.acquisition import things_eeg1
from src.acquisition.things_eeg2 import lister_images, nom_concept

MODELE_DEFAUT = "ViT-H-14"
POIDS_DEFAUT = "laion2b_s32b_b79k"
PROMPT = "This picture is {}"


def journal(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def nom_fichier_features(modele: str = MODELE_DEFAUT, poids: str = POIDS_DEFAUT) -> str:
    return f"clip_{modele}_{poids}.pt".lower()


class Encodeur(Protocol):
    def encoder_images(self, chemins: Sequence[Path]) -> torch.Tensor: ...
    def encoder_textes(self, textes: Sequence[str]) -> torch.Tensor: ...


class EncodeurOpenClip:
    """Modèle OpenCLIP chargé une fois ; renvoie des vecteurs float32 normalisés sur le CPU."""

    def __init__(self, modele: str, poids: str, device: torch.device):
        import open_clip
        from PIL import Image

        self._image = Image
        precision = "fp16" if device.type == "cuda" else "fp32"
        self.modele, _, self.transformation = open_clip.create_model_and_transforms(
            modele, pretrained=poids, precision=precision, device=device)
        self.modele.eval()
        self.tokenizer = open_clip.get_tokenizer(modele)
        self.device = device

    def _normaliser(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return (x / x.norm(dim=-1, keepdim=True)).cpu()

    @torch.inference_mode()
    def encoder_images(self, chemins: Sequence[Path]) -> torch.Tensor:
        lot = torch.stack([self.transformation(self._image.open(c).convert("RGB")) for c in chemins])
        lot = lot.to(self.device, dtype=next(self.modele.parameters()).dtype)
        return self._normaliser(self.modele.encode_image(lot))

    @torch.inference_mode()
    def encoder_textes(self, textes: Sequence[str]) -> torch.Tensor:
        return self._normaliser(self.modele.encode_text(self.tokenizer(list(textes)).to(self.device)))


def encoder_par_lots(fonction, elements: Sequence, taille_lot: int, nom: str) -> torch.Tensor:
    morceaux, debut = [], time.time()
    for i in range(0, len(elements), taille_lot):
        morceaux.append(fonction(elements[i:i + taille_lot]))
        fait = min(i + taille_lot, len(elements))
        if fait == len(elements) or (i // taille_lot) % 20 == 0:
            ecoule = time.time() - debut
            reste = ecoule / fait * (len(elements) - fait)
            journal(f"{nom} : {fait}/{len(elements)} ({ecoule:.0f} s, reste ~{reste:.0f} s)")
    return torch.cat(morceaux)


def images_things_eeg2(racine_images: Path) -> dict[str, tuple[list[str], list[Path], list[str]]]:
    """Pour chaque partie : dossiers des concepts, fichiers images, noms des concepts en clair."""
    parties = {}
    for partie, dossier in (("test", "test_images"), ("train", "training_images")):
        concepts, fichiers = lister_images(Path(racine_images) / dossier)
        parties[partie] = concepts, fichiers, [nom_concept(c) for c in concepts]
    return parties


def images_things_eeg1(racine: Path) -> dict[str, tuple[list[str], list[Path], list[str]]]:
    images = things_eeg1.lire_images(racine)
    dossier = Path(racine) / things_eeg1.DOSSIER_IMAGES
    return {partie: (images[f"{partie}_concepts"], [dossier / f for f in images[partie]],
                     [c.replace("_", " ") for c in images[f"{partie}_concepts"]])
            for partie in ("test", "train")}


def extraire_features(racine_images: Path, encodeur: Encodeur, taille_lot: int = 64,
                      parties: dict | None = None) -> dict:
    """Calcule les vecteurs des images et des concepts, dans l'ordre des indices d'images de l'EEG."""
    resultat = {}
    for partie, (concepts, fichiers, noms) in (parties or images_things_eeg2(racine_images)).items():
        if not concepts or len(fichiers) % len(concepts):
            raise ValueError(f"{partie} : {len(fichiers)} images pour {len(concepts)} concepts, "
                             "chaque concept doit avoir le même nombre d'images")
        journal(f"{partie} : {len(concepts)} concepts, {len(fichiers)} images")
        resultat[f"{partie}_img"] = encoder_par_lots(encodeur.encoder_images, fichiers, taille_lot,
                                                     f"images {partie}")
        resultat[f"{partie}_txt"] = encoder_par_lots(encodeur.encoder_textes, [PROMPT.format(n) for n in noms],
                                                     taille_lot, f"textes {partie}")
        resultat[f"{partie}_fichiers"] = [f.relative_to(racine_images).as_posix() for f in fichiers]
        resultat[f"{partie}_concepts"] = concepts
    return resultat


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Calcule les embeddings CLIP des images.")
    parser.add_argument("--racine", type=Path, required=True, help="dossier des données")
    parser.add_argument("--jeu", choices=["things-eeg2", "things-eeg1"], default="things-eeg2")
    parser.add_argument("--modele", default=MODELE_DEFAUT)
    parser.add_argument("--poids", default=POIDS_DEFAUT)
    parser.add_argument("--taille-lot", type=int, default=64)
    parser.add_argument("--fraction-memoire-gpu", type=float, default=None,
                        help="part maximale de la mémoire GPU utilisable (GPU partagé), par ex. 0.5")
    parser.add_argument("--forcer", action="store_true", help="recalculer même si le fichier existe")
    args = parser.parse_args(argv)

    racine = args.racine.expanduser()
    sortie = racine / "features" / nom_fichier_features(args.modele, args.poids)
    if sortie.exists() and not args.forcer:
        journal(f"[terminé] {sortie} existe déjà (--forcer pour recalculer)")
        return

    if args.jeu == "things-eeg1" and not things_eeg1.images_extraites(racine):
        parser.error(f"images absentes de {racine / things_eeg1.DOSSIER_IMAGES} : préparer d'abord l'EEG "
                     "(src.acquisition.things_eeg1), puis extraire l'archive THINGS")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and args.fraction_memoire_gpu:
        torch.cuda.set_per_process_memory_fraction(args.fraction_memoire_gpu)
    journal(f"[démarrage] CLIP {args.modele} ({args.poids}) sur {device}"
            + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    encodeur = EncodeurOpenClip(args.modele, args.poids, device)
    debut = time.time()
    if args.jeu == "things-eeg1":
        resultat = extraire_features(racine / things_eeg1.DOSSIER_IMAGES, encodeur, args.taille_lot,
                                     images_things_eeg1(racine))
    else:
        resultat = extraire_features(racine / "images", encodeur, args.taille_lot)
    resultat.update(modele=args.modele, poids=args.poids, prompt=PROMPT,
                    date=datetime.now().isoformat(timespec="seconds"))

    sortie.parent.mkdir(parents=True, exist_ok=True)
    temporaire = sortie.with_suffix(".partiel")
    torch.save(resultat, temporaire)
    os.replace(temporaire, sortie)
    memoire = (f", mémoire GPU max {torch.cuda.max_memory_allocated(device) / 2**30:.1f} Go"
               if device.type == "cuda" else "")
    journal(f"[terminé] {sortie} ({time.time() - debut:.0f} s{memoire})")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
