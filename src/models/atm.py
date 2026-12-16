"""Encodeur EEG ATM (Li et al., 2024, « Visual Decoding and Reconstruction via EEG
Embeddings with Guided Diffusion »), réécrit pour ce projet.

Entrée : un essai EEG de forme (canaux, temps), par ex. (63, 250).
Sortie : un vecteur de dimension 1024, à rapprocher de l'embedding CLIP de l'image vue.

Trois blocs :

1. Attention entre canaux (ChannelAttention). Chaque canal devient un « mot » : sa série
   temporelle est projetée en un vecteur de dimension d_model, on ajoute une position
   (sinusoïdale, selon l'indice du canal) et un mot spécial propre au sujet, puis une couche
   Transformer laisse chaque canal regarder tous les autres.
2. Convolution temporelle puis spatiale (TemporalSpatialConv), reprise de ShallowNet :
   filtre temporel → moyenne glissante → filtre qui combine tous les canaux.
3. Tête de projection (ProjectionHead) : couche linéaire, bloc résiduel, LayerNorm.

Différences volontaires avec le code des auteurs (lu, pas copié) :
- après l'attention, on enlève le mot du sujet et on garde les 63 canaux (le code des
  auteurs garde le mot du sujet et perd le dernier canal) ;
- l'indice du sujet va de 0 à n_sujets - 1 (sub-01 → 0) : chez les auteurs, sub-10 tombe
  hors de la table et partage un vecteur par défaut.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ConfigATM:
    n_canaux: int = 63
    n_temps: int = 250
    n_sujets: int = 10
    # attention entre canaux
    d_model: int = 250
    n_tetes: int = 4
    n_couches: int = 1
    d_ff: int = 256
    dropout: float = 0.25
    # convolution temporelle puis spatiale
    n_filtres: int = 40
    noyau_temporel: int = 25
    pool_taille: int = 51
    pool_pas: int = 5
    dropout_conv: float = 0.5
    # projection
    dim_sortie: int = 1024
    dropout_proj: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)


def positions_sinusoidales(n_positions: int, dim: int) -> torch.Tensor:
    position = torch.arange(n_positions, dtype=torch.float32).unsqueeze(1)
    frequences = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n_positions, dim)
    pe[:, 0::2] = torch.sin(position * frequences)
    pe[:, 1::2] = torch.cos(position * frequences[: dim // 2])
    return pe


class AttentionMultiTetes(nn.Module):
    """Attention à plusieurs têtes ; dimension par tête = d_model // n_tetes (arrondi inférieur)."""

    def __init__(self, d_model: int, n_tetes: int, dropout: float):
        super().__init__()
        self.n_tetes = n_tetes
        self.d_tete = d_model // n_tetes
        interne = self.d_tete * n_tetes
        self.q = nn.Linear(d_model, interne)
        self.k = nn.Linear(d_model, interne)
        self.v = nn.Linear(d_model, interne)
        self.sortie = nn.Linear(interne, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape

        def tetes(t: torch.Tensor) -> torch.Tensor:
            return t.view(b, n, self.n_tetes, self.d_tete).transpose(1, 2)

        y = F.scaled_dot_product_attention(tetes(self.q(x)), tetes(self.k(x)), tetes(self.v(x)),
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.sortie(y.transpose(1, 2).reshape(b, n, -1))


class CoucheTransformer(nn.Module):
    """Couche Transformer à normalisation après chaque bloc (post-norm)."""

    def __init__(self, d_model: int, n_tetes: int, d_ff: int, dropout: float):
        super().__init__()
        self.attention = AttentionMultiTetes(d_model, n_tetes, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.attention(x)))
        y = self.dropout(self.ff2(self.dropout(F.gelu(self.ff1(x)))))
        return self.norm2(x + y)


class ChannelAttention(nn.Module):
    """(B, canaux, temps) → (B, canaux, d_model) : chaque canal est un mot de la séquence."""

    def __init__(self, cfg: ConfigATM):
        super().__init__()
        self.projection = nn.Linear(cfg.n_temps, cfg.d_model)
        self.register_buffer("positions", positions_sinusoidales(cfg.n_canaux, cfg.d_model),
                             persistent=False)
        self.sujets = nn.Embedding(cfg.n_sujets, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.couches = nn.ModuleList(CoucheTransformer(cfg.d_model, cfg.n_tetes, cfg.d_ff, cfg.dropout)
                                     for _ in range(cfg.n_couches))
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor, sujets: torch.Tensor) -> torch.Tensor:
        x = self.projection(x) + self.positions
        x = torch.cat([self.sujets(sujets).unsqueeze(1), x], dim=1)
        x = self.dropout(x)
        for couche in self.couches:
            x = couche(x)
        return self.norm(x)[:, 1:, :]


class TemporalSpatialConv(nn.Module):
    """(B, canaux, temps) → (B, n_filtres × temps réduit)."""

    def __init__(self, cfg: ConfigATM):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Conv2d(1, cfg.n_filtres, (1, cfg.noyau_temporel)),
            nn.AvgPool2d((1, cfg.pool_taille), (1, cfg.pool_pas)),
            nn.BatchNorm2d(cfg.n_filtres),
            nn.ELU(),
            nn.Conv2d(cfg.n_filtres, cfg.n_filtres, (cfg.n_canaux, 1)),
            nn.BatchNorm2d(cfg.n_filtres),
            nn.ELU(),
            nn.Dropout(cfg.dropout_conv),
            nn.Conv2d(cfg.n_filtres, cfg.n_filtres, (1, 1)),
        )

    @staticmethod
    def longueur_sortie(cfg: ConfigATM) -> int:
        apres_conv = cfg.d_model - cfg.noyau_temporel + 1
        if apres_conv < cfg.pool_taille:
            raise ValueError("d_model trop petit pour le noyau temporel et la moyenne glissante")
        return (apres_conv - cfg.pool_taille) // cfg.pool_pas + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reseau(x.unsqueeze(1)).flatten(1)


class ProjectionHead(nn.Module):
    def __init__(self, dim_entree: int, dim_sortie: int, dropout: float):
        super().__init__()
        self.lineaire = nn.Linear(dim_entree, dim_sortie)
        self.residuel = nn.Sequential(nn.GELU(), nn.Linear(dim_sortie, dim_sortie), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(dim_sortie)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lineaire(x)
        return self.norm(x + self.residuel(x))


class ATM(nn.Module):
    def __init__(self, cfg: ConfigATM | None = None):
        super().__init__()
        self.cfg = cfg or ConfigATM()
        self.attention = ChannelAttention(self.cfg)
        self.convolution = TemporalSpatialConv(self.cfg)
        dim_conv = self.cfg.n_filtres * TemporalSpatialConv.longueur_sortie(self.cfg)
        self.projection = ProjectionHead(dim_conv, self.cfg.dim_sortie, self.cfg.dropout_proj)
        # Facteur multiplicatif des similarités dans la perte contrastive (appris),
        # initialisé comme CLIP à 1 / 0,07 en échelle log et, comme ATM, utilisé tel quel.
        self.echelle_logits = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, x: torch.Tensor, sujets: torch.Tensor | None = None) -> torch.Tensor:
        if sujets is None:
            sujets = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return self.projection(self.convolution(self.attention(x, sujets)))


def indice_sujet(sujet: str) -> int:
    """« sub-01 » → 0, « sub-10 » → 9."""
    return int(sujet.split("-")[-1]) - 1


def compter_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)
