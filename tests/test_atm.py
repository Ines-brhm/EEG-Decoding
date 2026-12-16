import pytest
import torch

from src.models.atm import ATM, ChannelAttention, ConfigATM, TemporalSpatialConv, compter_parametres, indice_sujet
from src.models.losses import perte_contrastive


def test_formes_avec_la_configuration_d_atm():
    cfg = ConfigATM()
    modele = ATM(cfg).eval()
    x = torch.randn(3, 63, 250)
    assert modele(x, torch.tensor([0, 4, 9])).shape == (3, 1024)
    assert ChannelAttention(cfg)(x, torch.zeros(3, dtype=torch.long)).shape == (3, 63, 250)
    assert TemporalSpatialConv.longueur_sortie(cfg) == 36          # 40 filtres × 36 = 1440 comme ATM
    assert 3_000_000 < compter_parametres(modele) < 3_500_000


def test_le_sujet_change_la_sortie():
    torch.manual_seed(0)
    modele = ATM().eval()
    x = torch.randn(1, 63, 250)
    with torch.no_grad():
        a = modele(x, torch.tensor([0]))
        b = modele(x, torch.tensor([1]))
        c = modele(x)                                   # sujet 0 par défaut
    assert not torch.allclose(a, b)
    torch.testing.assert_close(a, c)


def test_indices_des_sujets():
    assert indice_sujet("sub-01") == 0 and indice_sujet("sub-10") == 9


def test_d_model_trop_petit():
    with pytest.raises(ValueError):
        ATM(ConfigATM(d_model=60))


def test_gradients_et_perte():
    torch.manual_seed(0)
    cfg = ConfigATM(n_canaux=8, n_temps=40, d_model=80, n_filtres=4, noyau_temporel=5, pool_taille=11,
                    dim_sortie=16, d_ff=16)
    modele = ATM(cfg)
    cibles = torch.nn.functional.normalize(torch.randn(6, 16), dim=1)
    perte = perte_contrastive(modele(torch.randn(6, 8, 40)), cibles, modele.echelle_logits)
    perte.backward()
    assert torch.isfinite(perte)
    assert all(p.grad is not None for p in modele.parameters())


def test_perte_contrastive():
    cibles = torch.nn.functional.normalize(torch.randn(5, 7), dim=1)
    echelle = torch.tensor(50.0)
    assert perte_contrastive(cibles, cibles, echelle) < 0.05          # alignement parfait
    melange = cibles[torch.tensor([1, 2, 3, 4, 0])]
    assert perte_contrastive(melange, cibles, echelle) > 1.0           # mauvaises paires
    logits = echelle * cibles @ melange.T
    attendu = (torch.nn.functional.cross_entropy(logits, torch.arange(5))
               + torch.nn.functional.cross_entropy(logits.T, torch.arange(5))) / 2
    torch.testing.assert_close(perte_contrastive(cibles, melange, echelle), attendu)
