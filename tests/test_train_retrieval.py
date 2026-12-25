import copy
import json

import numpy as np
import pytest
import torch

from src.training import train_retrieval as tr
from src.training.donnees import JeuEEG2, preparer_groupe
from tests.conftest import CONFIG_MINI


def lancer(donnees, tmp_path, config=None, *extra, sujets=("sub-01",)):
    chemin_config = tmp_path / "config.json"
    chemin_config.write_text(json.dumps(config or CONFIG_MINI), encoding="utf-8")
    sortie = tmp_path / "calcul"
    tr.main(["--config", str(chemin_config), "--donnees", str(donnees["racine"]),
             "--sortie", str(sortie), "--sujets", *sujets, "--device", "cpu", *extra])
    return sortie


def lancer_commun(donnees, tmp_path, config=None, *extra):
    return lancer(donnees, tmp_path, config, "--multi-sujets", *extra, sujets=donnees["sujets"])


def lire_historique(sortie, modele="sub-01"):
    lignes = (sortie / modele / "historique.jsonl").read_text(encoding="utf-8").splitlines()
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


# --------------------------------------------------------------------------- un modèle commun à plusieurs sujets

def test_groupe_reunit_les_essais_de_chaque_sujet(donnees_deux_sujets):
    racine, sujets = donnees_deux_sujets["racine"], ["sub-01", "sub-02"]
    jeu = JeuEEG2(racine, tr.charger_features(racine / "features" / "factice.pt"), 2, 0)
    seuls = {s: jeu.charger(s) for s in sujets}
    groupe = preparer_groupe(jeu, sujets, sujets, sujets)
    n = len(seuls["sub-01"].x_train)

    assert groupe.x_train.shape == (2 * n, *seuls["sub-01"].x_train.shape[1:])
    assert groupe.x_train.dtype == seuls["sub-01"].x_train.dtype
    # chaque essai garde son sujet : sub-01 → 0, sub-02 → 1
    assert (groupe.sujet_train[:n] == 0).all() and (groupe.sujet_train[n:] == 1).all()
    assert np.array_equal(groupe.x_train[:n], seuls["sub-01"].x_train)
    assert np.array_equal(groupe.x_train[n:], seuls["sub-02"].x_train)
    assert np.array_equal(groupe.img_train, np.tile(seuls["sub-01"].img_train, 2))
    # concepts de validation absents de l'entraînement
    par_concept = donnees_deux_sujets["par_concept"]
    assert not np.isin(jeu.img_val // par_concept, groupe.img_train // par_concept).any()
    assert set(groupe.tests) == set(groupe.validations) == set(sujets)
    assert all(d.x_train is None for d in groupe.tests.values())


def test_un_modele_commun_teste_sur_chaque_sujet(donnees_deux_sujets, tmp_path):
    sortie = lancer_commun(donnees_deux_sujets, tmp_path)
    n_test = donnees_deux_sujets["n_test"]

    # un seul modèle, dans « commun » ; aucun dossier par sujet
    assert (sortie / "commun" / "modele_final.pt").exists()
    assert not (sortie / "sub-01").exists() and not (sortie / "sub-02").exists()
    assert json.loads((sortie / "config.json").read_text(encoding="utf-8"))["mode"] == "multi-sujets"

    final = json.loads((sortie / "commun" / "final.json").read_text(encoding="utf-8"))
    assert final["sujets"] == ["sub-01", "sub-02"] and final["epoch_retenue"] == 2
    assert set(final["par_sujet"]) == {"sub-01", "sub-02"}
    for sujet, r in final["par_sujet"].items():
        assert r["sujet"] == sujet and r["n_images_test"] == n_test and r["repetitions_test"] == 6
        assert 0 <= r["test_essais_moyennes"][str(n_test)]["top1"] <= 1

    historique = lire_historique(sortie, "commun")
    assert [h["epoch"] for h in historique] == [1, 2]
    for h in historique:   # suivi : la moyenne des sujets, et le détail
        par_sujet = h["test_top1_par_sujet"]
        assert set(par_sujet) == {"sub-01", "sub-02"}
        assert h["test_top1"] == pytest.approx(sum(par_sujet.values()) / 2, abs=1e-3)

    embeddings = torch.load(sortie / "commun" / "embeddings_test.pt")
    assert {s: e.shape for s, e in embeddings.items()} == {
        s: (n_test, donnees_deux_sujets["dim"]) for s in ("sub-01", "sub-02")}

    resume = json.loads((sortie / "resume.json").read_text(encoding="utf-8"))
    assert resume["mode"] == "un modèle commun"
    assert set(resume["sujets"]) == {"sub-01", "sub-02"}
    assert resume["moyenne_sujets"]["top1"]["n"] == 2
    assert set(resume["sujets"]["sub-02"]["top1_parmi"]) == {"2", "4", str(n_test)}
    progression = json.loads((sortie / "progression.json").read_text(encoding="utf-8"))
    assert progression["sujet"] == "commun" and progression["reste_estime_s"] == 0

    # relancer un calcul terminé ne refait rien
    lancer_commun(donnees_deux_sujets, tmp_path)
    assert len(lire_historique(sortie, "commun")) == 2


def test_modele_commun_reprise_identique(donnees_deux_sujets, tmp_path):
    d_continu, d_coupe = tmp_path / "continu", tmp_path / "coupe"
    d_continu.mkdir()
    d_coupe.mkdir()
    lancer_commun(donnees_deux_sujets, d_continu)
    lancer_commun(donnees_deux_sujets, d_coupe, None, "--arret-apres-epochs", "1")
    assert not (d_coupe / "calcul" / "commun" / "final.json").exists()
    lancer_commun(donnees_deux_sujets, d_coupe)

    continu = lire_historique(d_continu / "calcul", "commun")
    coupe = lire_historique(d_coupe / "calcul", "commun")
    assert [h["epoch"] for h in coupe] == [1, 2]
    for a, b in zip(continu, coupe):
        assert a["perte"] == pytest.approx(b["perte"], rel=1e-5)
        assert a["test_top1_par_sujet"] == b["test_top1_par_sujet"]


def test_modele_commun_avec_validation(donnees_deux_sujets, tmp_path):
    config = copy.deepcopy(CONFIG_MINI)
    config["entrainement"].update(concepts_validation=2, epochs=3)
    sortie = lancer_commun(donnees_deux_sujets, tmp_path, config)
    final = json.loads((sortie / "commun" / "final.json").read_text(encoding="utf-8"))
    historique = lire_historique(sortie, "commun")
    meilleure = max(historique, key=lambda h: h["val_top1"])["epoch"]   # premier maximum, comme l'entraînement
    assert final["critere"] == "meilleure epoch en validation"
    assert final["epoch_retenue"] == meilleure
    assert all(r["epoch_retenue"] == meilleure for r in final["par_sujet"].values())


def test_modes_jamais_melanges(donnees_deux_sujets, tmp_path):
    # --multi-sujets n'a pas de sens avec un seul sujet
    with pytest.raises(SystemExit):
        lancer(donnees_deux_sujets, tmp_path, None, "--multi-sujets", sujets=("sub-01",))
    # un dossier de calcul « un modèle par sujet » refuse le modèle commun
    lancer(donnees_deux_sujets, tmp_path, None, "--arret-apres-epochs", "1")
    with pytest.raises(SystemExit):
        lancer_commun(donnees_deux_sujets, tmp_path)


def test_un_modele_par_sujet_inchange_avec_deux_sujets(donnees_deux_sujets, tmp_path):
    sortie = lancer(donnees_deux_sujets, tmp_path, sujets=("sub-01", "sub-02"))
    for sujet in ("sub-01", "sub-02"):
        final = json.loads((sortie / sujet / "final.json").read_text(encoding="utf-8"))
        assert final["sujet"] == sujet and "par_sujet" not in final
    resume = json.loads((sortie / "resume.json").read_text(encoding="utf-8"))
    assert resume["mode"] == "un modèle par sujet" and resume["moyenne_sujets"]["top1"]["n"] == 2
