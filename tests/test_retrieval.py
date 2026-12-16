import pytest
import torch

from src.evaluation.retrieval import precision_k_parmi, precision_topk, rangs


def test_rangs_et_topk():
    sim = torch.tensor([[0.9, 0.1, 0.5],     # bonne réponse 0 : 1re
                        [0.8, 0.2, 0.7],     # bonne réponse 1 : 3e
                        [0.1, 0.6, 0.3]])    # bonne réponse 2 : 2e
    cibles = torch.tensor([0, 1, 2])
    assert rangs(sim, cibles).tolist() == [0, 2, 1]
    assert precision_topk(sim, cibles, ks=(1, 2, 3)) == pytest.approx({"top1": 1 / 3, "top2": 2 / 3, "top3": 1.0})


def test_k_parmi_toutes_egale_topk():
    sim = torch.randn(20, 20)
    cibles = torch.arange(20)
    assert precision_k_parmi(sim, cibles, 20) == precision_topk(sim, cibles)


def test_k_parmi_parfait_et_hasard():
    n = 200
    cibles = torch.arange(n)
    parfait = torch.eye(n)
    assert precision_k_parmi(parfait, cibles, 2)["top1"] == 1.0
    hasard = torch.randn(n, n, generator=torch.Generator().manual_seed(1))
    for k in (2, 4, 10):
        assert precision_k_parmi(hasard, cibles, k, tirages=20)["top1"] == pytest.approx(1 / k, abs=0.05)


def test_k_parmi_reproductible_et_jamais_la_bonne_en_distractrice():
    sim = torch.randn(50, 50)
    cibles = torch.arange(50)
    assert precision_k_parmi(sim, cibles, 10, graine=3) == precision_k_parmi(sim, cibles, 10, graine=3)
    # si la bonne image pouvait être tirée comme distractrice, ce score parfait baisserait
    assert precision_k_parmi(torch.eye(50), cibles, 49, tirages=5)["top1"] == 1.0


def test_k_invalide():
    with pytest.raises(ValueError):
        precision_k_parmi(torch.randn(5, 5), torch.arange(5), 6)
