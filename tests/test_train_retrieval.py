import copy
import json

import pytest
import torch

from src.training import train_retrieval as tr
from tests.conftest import CONFIG_MINI


def lancer(donnees, tmp_path, config=None, *extra):
    chemin_config = tmp_path / "config.json"
    chemin_config.write_text(json.dumps(config or CONFIG_MINI), encoding="utf-8")
    sortie = tmp_path / "calcul"
    tr.main(["--config", str(chemin_config), "--donnees", str(donnees["racine"]),
             "--sortie", str(sortie), "--sujets", "sub-01", "--device", "cpu", *extra])
    return sortie


def lire_historique(sortie):
    lignes = (sortie / "sub-01" / "historique.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lignes]


def test_entrainement_complet(donnees_factices, tmp_path):
    sortie = lancer(donnees_factices, tmp_path)
    final = json.loads((sortie / "sub-01" / "final.json").read_text(encoding="utf-8"))
    n_test = donnees_factices["n_test"]

    assert final["epoch_retenue"] == 2 and final["critere"] == "dernière epoch"
    assert final["n_images_test"] == n_test and final["repetitions_test"] == 6
    assert set(final["test_essais_moyennes"]) == {"2", "4", str(n_test)}
    assert 0 <= final["test_essais_moyennes"][str(n_test)]["top1"] <= 1
    assert final["type_donnees"] == "float16"
    assert [h["epoch"] for h in lire_historique(sortie)] == [1, 2]
    assert torch.load(sortie / "sub-01" / "embeddings_test.pt").shape == (n_test, donnees_factices["dim"])
    resume = json.loads((sortie / "resume.json").read_text(encoding="utf-8"))
    assert resume["moyenne_sujets"]["top1"]["n"] == 1
    progression = json.loads((sortie / "progression.json").read_text(encoding="utf-8"))
    assert progression["epoch"] == 2 and progression["reste_estime_s"] == 0

    # relancer un calcul terminé ne refait rien
    lancer(donnees_factices, tmp_path)
    assert len(lire_historique(sortie)) == 2


def test_reprise_apres_interruption_identique(donnees_factices, tmp_path):
    d_continu, d_coupe = tmp_path / "continu", tmp_path / "coupe"
    d_continu.mkdir()
    d_coupe.mkdir()
    lancer(donnees_factices, d_continu)
    lancer(donnees_factices, d_coupe, None, "--arret-apres-epochs", "1")
    assert not (d_coupe / "calcul" / "sub-01" / "final.json").exists()
    assert len(lire_historique(d_coupe / "calcul")) == 1
    lancer(donnees_factices, d_coupe)

    continu = lire_historique(d_continu / "calcul")
    coupe = lire_historique(d_coupe / "calcul")
    assert [h["epoch"] for h in coupe] == [1, 2]
    for a, b in zip(continu, coupe):
        assert a["perte"] == pytest.approx(b["perte"], rel=1e-5)
        assert a["test_top1"] == b["test_top1"]


def test_configuration_modifiee_refusee(donnees_factices, tmp_path):
    lancer(donnees_factices, tmp_path, None, "--arret-apres-epochs", "1")
    autre = copy.deepcopy(CONFIG_MINI)
    autre["entrainement"]["lr"] = 0.01
    with pytest.raises(SystemExit):
        lancer(donnees_factices, tmp_path, autre)


def test_validation_choisit_la_meilleure_epoch(donnees_factices, tmp_path):
    config = copy.deepcopy(CONFIG_MINI)
    config["entrainement"].update(concepts_validation=2, epochs=3)
    sortie = lancer(donnees_factices, tmp_path, config)
    final = json.loads((sortie / "sub-01" / "final.json").read_text(encoding="utf-8"))
    historique = lire_historique(sortie)
    meilleure = max(historique, key=lambda h: h["val_top1"])["epoch"]
    assert final["critere"] == "meilleure epoch en validation"
    assert final["epoch_retenue"] == meilleure
    assert (sortie / "sub-01" / "meilleur.pt").exists()


def test_donnees_ou_features_manquantes(donnees_factices, tmp_path):
    with pytest.raises(SystemExit):
        tr.main(["--config", "configs/atm.json", "--donnees", str(tmp_path / "rien"),
                 "--sortie", str(tmp_path / "x"), "--device", "cpu"])
    config = copy.deepcopy(CONFIG_MINI)
    config["features"] = "absent.pt"
    with pytest.raises(SystemExit):
        lancer(donnees_factices, tmp_path, config)


def test_configuration_du_depot_coherente():
    cfg = json.loads(open("configs/atm.json", encoding="utf-8").read())
    from src.models.atm import ATM, ConfigATM
    modele = ATM(ConfigATM(**cfg["modele"]))
    assert modele(torch.randn(2, 63, 250)).shape == (2, 1024)
    assert cfg["entrainement"]["concepts_validation"] == 0


def test_gpu_toujours_designe_avec_son_numero(monkeypatch):
    # torch.cuda.set_per_process_memory_fraction refuse « cuda » sans numéro
    assert tr.choisir_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert tr.choisir_device("auto") == torch.device("cuda", 0)
    assert tr.choisir_device("cuda") == torch.device("cuda", 0)
    assert tr.choisir_device("cuda:1") == torch.device("cuda", 1)
