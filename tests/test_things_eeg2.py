import io
import json
import tarfile

import numpy as np
import pytest

from src.acquisition import things_eeg2 as te
from tests.conftest import ecrire_source, signaux


def test_lecture_des_trois_formats(tmp_path):
    donnees = signaux(3, 2, 0, n_canaux=4, n_temps=10)
    ecrire_source(tmp_path / "pickle.npy", donnees)
    np.save(tmp_path / "dict.npy", {"preprocessed_eeg_data": donnees, "times": np.arange(10), "ch_names": list("abcd")})
    np.save(tmp_path / "brut.npy", donnees)
    for nom in ("pickle.npy", "dict.npy", "brut.npy"):
        lu, temps, canaux = te.lire_fichier_source(tmp_path / nom)
        np.testing.assert_allclose(lu, donnees)
        if nom != "brut.npy":
            assert len(temps) == 10 and len(canaux) == 4


def test_conversion_float16_et_axe_des_temps(tmp_path):
    donnees = signaux(5, 4, 0, n_canaux=6, n_temps=50)
    source = ecrire_source(tmp_path / "src.npy", donnees, n_temps_axe=60)
    destination = tmp_path / "eeg" / "sub-01" / "train.npy"
    description = te.convertir_eeg(source, destination, provenance="test")

    assert description["type"] == "float16"
    assert description["erreur_relative_float16"] < 1e-3
    assert description["forme"] == [5, 4, 6, 50]
    assert len(description["temps_s"]) == 50 and description["temps_s"][0] == 0.0
    assert description["frequence_hz"] == pytest.approx(250)
    assert "ramené" in description["note_temps"]
    lu = np.load(destination, mmap_mode="r")
    np.testing.assert_allclose(lu, donnees, rtol=2e-3, atol=2e-3)
    assert json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))["type"] == "float16"
    assert not list(destination.parent.glob("*partiel*"))


def test_conversion_float32_si_float16_trop_imprecis(tmp_path):
    donnees = signaux(4, 2, 0, n_canaux=3, n_temps=20) * 1e-6   # des volts : trop petits pour float16
    source = ecrire_source(tmp_path / "src.npy", donnees)
    description = te.convertir_eeg(source, tmp_path / "out.npy", provenance="test")
    assert description["type"] == "float32"
    np.testing.assert_allclose(np.load(tmp_path / "out.npy"), donnees, rtol=1e-6)


def test_preparer_sujet_telecharge_convertit_puis_supprime(tmp_path, monkeypatch):
    monkeypatch.setattr(te, "verifier_espace", lambda *a, **k: None)
    appels = []

    def faux_telechargement(nom, dossier):
        appels.append(nom)
        n_images, n_rep = (8, 3) if "test" in nom else (12, 2)
        return ecrire_source(dossier / nom, signaux(n_images, n_rep, len(appels), n_canaux=4, n_temps=16))

    racine = tmp_path / "racine"
    te.preparer_sujet(racine, "sub-02", telecharger=faux_telechargement)
    assert appels == ["Preprocessed_data_250Hz/sub-02/preprocessed_eeg_test.npy",
                      "Preprocessed_data_250Hz/sub-02/preprocessed_eeg_training.npy"]
    assert te.charger_eeg(racine, "sub-02", "train").shape == (12, 2, 4, 16)
    assert te.charger_eeg(racine, "sub-02", "test").shape == (8, 3, 4, 16)
    assert not (racine / "_telechargement").exists()

    te.preparer_sujet(racine, "sub-02", telecharger=faux_telechargement)   # déjà prêt
    assert len(appels) == 2


def test_extraction_images_ignore_le_reste(tmp_path):
    archive = tmp_path / "images_set.tar.gz"
    contenu = {
        "images_set/training_images/00001_aardvark/aardvark_01b.jpg": b"a",
        "images_set/test_images/00001_air_conditioner/x.jpg": b"b",
        "images_set/._training_images": b"mac",
        "images_set/autre/readme.txt": b"c",
        "../training_images/evil.jpg": b"d",
    }
    with tarfile.open(archive, "w:gz") as tar:
        for nom, octets in contenu.items():
            info = tarfile.TarInfo(nom)
            info.size = len(octets)
            tar.addfile(info, io.BytesIO(octets))
    destination = tmp_path / "images"
    assert te.extraire_images(archive, destination) == 2
    assert (destination / "training_images/00001_aardvark/aardvark_01b.jpg").read_bytes() == b"a"
    assert (destination / "test_images/00001_air_conditioner/x.jpg").exists()
    assert not (tmp_path / "evil.jpg").exists()


def test_ordre_des_images_et_noms_de_concepts(tmp_path):
    for concept, images in {"00002_b_c": ["z.jpg", "a.png"], "00001_a": ["m.JPG", "note.txt"]}.items():
        (tmp_path / concept).mkdir()
        for image in images:
            (tmp_path / concept / image).write_bytes(b"")
    concepts, fichiers = te.lister_images(tmp_path)
    assert concepts == ["00001_a", "00002_b_c"]
    assert [f.name for f in fichiers] == ["m.JPG", "a.png", "z.jpg"]
    assert te.nom_concept("00002_air_conditioner") == "air conditioner"
    assert te.nom_concept("sansnumero") == "sansnumero"


def test_ligne_de_commande_refuse_un_sujet_inconnu(tmp_path):
    with pytest.raises(SystemExit):
        te.main(["--racine", str(tmp_path), "--sujets", "sub-11"])
