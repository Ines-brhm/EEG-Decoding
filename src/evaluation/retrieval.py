"""Métriques d'identification : retrouver l'image vue parmi des images candidates.

Pour chaque essai EEG (ou moyenne d'essais), on calcule sa similarité avec le vecteur
CLIP de chaque image candidate et on regarde le rang de la bonne image.

- top-k parmi toutes les candidates : la bonne image est-elle dans les k plus proches ?
- « k parmi » (k-way) : comme ATM, on tire au hasard k - 1 images distractrices en plus de
  la bonne, et on regarde si la bonne arrive première (ou dans le top 5). Le hasard vaut 1/k.
  On répète le tirage plusieurs fois avec une graine fixe pour un résultat stable.
"""
from __future__ import annotations

import torch


def similarites(eeg: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    return eeg.float() @ images.float().T


def rangs(sim: torch.Tensor, cibles: torch.Tensor) -> torch.Tensor:
    """Nombre de candidates strictement mieux classées que la bonne (0 = première)."""
    bonne = sim.gather(1, cibles.view(-1, 1))
    return (sim > bonne).sum(dim=1)


def precision_topk(sim: torch.Tensor, cibles: torch.Tensor, ks=(1, 5)) -> dict[str, float]:
    r = rangs(sim, cibles)
    return {f"top{k}": (r < k).float().mean().item() for k in ks if k <= sim.shape[1]}


def precision_k_parmi(sim: torch.Tensor, cibles: torch.Tensor, k: int, tirages: int = 10,
                      graine: int = 0, ks=(1, 5)) -> dict[str, float]:
    n_requetes, n_candidates = sim.shape
    if not 2 <= k <= n_candidates:
        raise ValueError(f"k = {k} impossible avec {n_candidates} candidates")
    if k == n_candidates:
        return precision_topk(sim, cibles, ks)
    generateur = torch.Generator().manual_seed(graine)
    bonne = sim.gather(1, cibles.view(-1, 1))
    totaux = {kk: 0.0 for kk in ks if kk < k}
    for _ in range(tirages):
        cles = torch.rand(n_requetes, n_candidates, generator=generateur)
        cles[torch.arange(n_requetes), cibles.cpu()] = 2.0  # la bonne image n'est jamais tirée
        distractrices = cles.argsort(dim=1)[:, : k - 1].to(sim.device)
        r = (sim.gather(1, distractrices) > bonne).sum(dim=1)
        for kk in totaux:
            totaux[kk] += (r < kk).float().mean().item()
    return {f"top{kk}": v / tirages for kk, v in totaux.items()}
