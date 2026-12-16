"""Pertes pour l'alignement EEG ↔ images."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def perte_contrastive(eeg: torch.Tensor, cibles: torch.Tensor, echelle: torch.Tensor) -> torch.Tensor:
    """Perte contrastive symétrique de CLIP (InfoNCE dans les deux sens).

    Dans un lot de B essais, l'essai i doit être plus proche de sa cible i que des B - 1
    autres cibles, et réciproquement. `echelle` multiplie les similarités (produits
    scalaires) ; comme dans ATM, les vecteurs EEG ne sont pas normalisés.
    """
    logits = echelle * eeg @ cibles.T
    labels = torch.arange(eeg.shape[0], device=eeg.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
