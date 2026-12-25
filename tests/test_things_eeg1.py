"""THINGS-EEG1 : découpage des enregistrements de l'équipe, protocole, et personne jamais vue.

Les enregistrements sont factices mais au vrai format : un .fif lu par MNE et un .csv par personne.
"""
import copy
import csv
import hashlib
import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

from src.acquisition import things_eeg1 as e1
from src.preprocessing.clip_features import extraire_features, images_things_eeg1
from src.training import train_retrieval as tr
from src.training.donnees import JeuEEG1, preparer_groupe
from tests.conftest import CONFIG_MINI
from tests.test_clip_features import EncodeurFactice

mne = pytest.importorskip("mne")
CONCEPTS = [f"objet_{c}" for c in "abcdefghijk"]     # 11 concepts × 12 images
CONCEPTS_TEST = [f"objet_{c}" for c in "bdegj"]      # leurs images de test sont nouvelles, pas le concept
SUJETS = ["sub-02", "sub-03", "sub-04", "sub-05"]
CANAUX, PAS = 4, 25


def ecrire_enregistrement(dossier, sujet, graine):
    """Signal continu, 132 images d'entraînement puis 5 images de test vues 4 fois, dans le désordre."""
    rng = np.random.default_rng(graine)
    train = [(f"{c}/{c}_{i:02d}s.jpg", 0) for c in CONCEPTS for i in range(12)]
    test = [(f"{c}/{c}_13n.jpg", 1) for c in CONCEPTS_TEST for _ in range(4)]
    ordre = [train[i] for i in rng.permutation(len(train))] + [test[i] for i in rng.permutation(len(test))]
    n_points = 200 + PAS * len(ordre) + 200
    signal = rng.standard_normal((CANAUX, n_points)) * 1e-5 * np.arange(1, CANAUX + 1)[:, None]
    motif = {nom: np.random.default_rng(i).standard_normal((CANAUX, 20)) * 4e-5
             for i, nom in enumerate(sorted({n for n, _ in ordre}))}
    lignes = []
    for k, (nom, partie) in enumerate(ordre):
        instant = 200 + PAS * k
        signal[:, instant + 5:instant + 25] += motif[nom]
        concept = nom.split("/")[0]
        lignes.append({"isteststim": partie, "object": "-1" if partie else concept,
                       "stim": "stimuli\\" + nom.replace("/", "\\"), "istarget": int(k == 3),
                       "eeg_sample": instant, "epoch_kept": str(k != 5)})
    info = mne.create_info([f"C{i}" for i in range(CANAUX)], 250.0, "eeg")
    dossier.mkdir(parents=True, exist_ok=True)
    fif = dossier / f"{sujet}_preprocessed_raw.fif"
    mne.io.RawArray(signal, info, first_samp=40, verbose="ERROR").save(fif, verbose="ERROR")
    with open(dossier / f"{sujet}_metadata.csv", "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, list(lignes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    return fif, lignes


@pytest.fixture(scope="module")
def eeg1(tmp_path_factory):
    """Racine préparée pour 4 personnes, avec images et vecteurs « CLIP » factices. Lecture seule."""
    base = tmp_path_factory.mktemp("eeg1")
    sources, racine = base / "sources", base / "things-eeg1"
    lignes = {s: ecrire_enregistrement(sources, s, i)[1] for i, s in enumerate(SUJETS)}

    def telecharger(nom, dossier):
        cible = dossier / nom
        cible.write_bytes((sources / nom).read_bytes())
        return cible

    racine.mkdir()
    for s in SUJETS:
        e1.preparer_sujet(racine, s, telecharger)
    images = e1.lire_images(racine)
    assert not e1.images_extraites(racine)
    for nom in images["train"] + images["test"]:
        chemin = racine / e1.DOSSIER_IMAGES / nom
        chemin.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(chemin)
    assert e1.images_extraites(racine)
    features = extraire_features(racine / e1.DOSSIER_IMAGES, EncodeurFactice(), 50, images_things_eeg1(racine))
    (racine / "features").mkdir()
    torch.save(features, racine / "features" / "factice.pt")
    return {"racine": racine, "sources": sources, "lignes": lignes, "telecharger": telecharger}


def configuration(**entrainement):
    config = copy.deepcopy(CONFIG_MINI)
    config["jeu"] = "things-eeg1"
    config["modele"]["n_sujets"] = 50
    config["entrainement"].update({"concepts_validation": 2, "personnes_validation": 1,
                                   "critere_validation": "top1", "donnees_sur_gpu": True, **entrainement})
    return config


def lancer(eeg1, tmp_path, *options, config=None):
    chemin = tmp_path / "config.json"
    chemin.write_text(json.dumps(config or configuration()), encoding="utf-8")
    tr.main(["--config", str(chemin), "--donnees", str(eeg1["racine"]), "--sortie", str(tmp_path / "calcul"),
             "--device", "cpu", *options])
    return tmp_path / "calcul"


def lire(chemin):
    return json.loads(chemin.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- préparation

def test_decoupage_identique_a_mne(eeg1):
    fif = eeg1["sources"] / "sub-02_preprocessed_raw.fif"
    instants = np.array([l["eeg_sample"] for l in eeg1["lignes"]["sub-02"]])
    signal, canaux = e1.lire_signal(fif)
    brut = mne.io.read_raw_fif(fif, verbose="ERROR")
    evenements = np.column_stack([instants + brut.first_samp, np.zeros_like(instants), np.ones_like(instants)])
    attendu = mne.Epochs(brut, evenements, tmin=-0.1, tmax=0.5, baseline=(-0.1, 0), preload=True,
                         verbose="ERROR").get_data(copy=True) * 1e6
    assert canaux == brut.ch_names and attendu.shape == (len(instants), CANAUX, 151)
    np.testing.assert_allclose(e1.decouper(signal, instants), attendu, atol=1e-3)


def test_essais_gardes_images_et_normalisation(eeg1):
    lignes = eeg1["lignes"]["sub-03"]
    images = e1.lire_images(eeg1["racine"])
    gardes = [l for l in lignes if l["epoch_kept"] == "True" and not l["istarget"]]
    for partie in ("train", "test"):
        x, indices = e1.charger_essais(eeg1["racine"], "sub-03", partie)
        attendus = [e1.image_de(l) for l in gardes if e1.est_test(l) == (partie == "test")]
        assert [images[partie][i] for i in indices] == attendus and len(x) == len(attendus)
    x, _ = e1.charger_essais(eeg1["racine"], "sub-03", "train")
    assert len(x) == 132 - 2      # une image cible et un essai rejeté en moins
    np.testing.assert_allclose(x.mean(axis=(0, 2), dtype=np.float64), 0, atol=1e-2)
    np.testing.assert_allclose(x.std(axis=(0, 2), dtype=np.float64), 1, atol=1e-2)


def test_deja_pret_n_est_pas_retelecharge(eeg1):
    def interdit(*_):
        raise AssertionError("ne doit rien télécharger")
    e1.preparer_sujet(eeg1["racine"], "sub-02", interdit)


def test_telechargement_verifie(tmp_path, monkeypatch):
    contenu = b"signal"
    pointeur = f"version x\noid sha256:{hashlib.sha256(contenu).hexdigest()}\nsize {len(contenu)}\n".encode()
    recu = {"lfs": contenu}
    monkeypatch.setattr(e1.urllib.request, "urlopen",
                        lambda url, timeout: io.BytesIO(recu["lfs"] if url.startswith(e1.URL_LFS) else pointeur))
    assert e1.telecharger_equipe("a.fif", tmp_path).read_bytes() == contenu
    recu["lfs"] = b"tronq"
    with pytest.raises(RuntimeError, match="incorrect"):
        e1.telecharger_equipe("a.fif", tmp_path)
    assert not (tmp_path / "a.fif").exists()


# --------------------------------------------------------------------------- protocole

def test_concepts_du_test_et_de_validation_jamais_appris(eeg1):
    racine = eeg1["racine"]
    features = tr.charger_features(racine / "features" / "factice.pt")
    jeu = JeuEEG1(racine, features, 2, 0)
    groupe = preparer_groupe(jeu, ["sub-04", "sub-05"], ["sub-02"], ["sub-03"], numero_commun=True)
    appris = {features["train_concepts"][i] for i in groupe.img_train // 12}
    validation = {features["train_concepts"][i] for i in jeu.concepts_val}
    assert len(validation) == 2 and not appris & validation
    assert not appris & set(CONCEPTS_TEST) and not validation & set(CONCEPTS_TEST)
    assert appris | validation | set(CONCEPTS_TEST) == set(CONCEPTS)

    # le tableau commun contient exactement les essais des deux personnes d'entraînement
    attendu = np.concatenate([jeu.charger(s).x_train for s in ("sub-04", "sub-05")])
    assert np.array_equal(groupe.x_train, attendu)
    assert (groupe.sujet_train == 0).all()          # le modèle ne sait pas qui est la personne
    assert set(groupe.tests) == {"sub-02"} and set(groupe.validations) == {"sub-03"}

    # moyenne des répétitions de chaque image de test
    x, images = e1.charger_essais(racine, "sub-02", "test")
    d = groupe.tests["sub-02"]
    assert d.cibles_test.tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(d.x_test_moyen[1], np.asarray(x[images == 1], np.float32).mean(axis=0), atol=1e-5)
    assert jeu.img_val.shape == (2, 12) and groupe.validations["sub-03"].cibles_val.tolist() == [0, 1]


def test_personne_jamais_vue(eeg1, tmp_path):
    sortie = lancer(eeg1, tmp_path, "--sujets", *SUJETS, "--inter-sujets", "--sujets-testes", "sub-02")
    assert [d.name for d in sortie.iterdir() if d.is_dir()] == ["sans-sub-02"]
    # la suite complète les personnes manquantes sans refaire la première
    date = lire(sortie / "sans-sub-02" / "final.json")["date"]
    lancer(eeg1, tmp_path, "--sujets", *SUJETS, "--inter-sujets")
    assert lire(sortie / "sans-sub-02" / "final.json")["date"] == date

    for sujet in SUJETS:
        final = lire(sortie / f"sans-{sujet}" / "final.json")
        entrainement, validation = final["sujets_entrainement"], final["sujets_validation"]
        assert final["sujet"] == sujet and sujet not in entrainement + validation
        assert len(validation) == 1 and sorted([sujet, *entrainement, *validation]) == SUJETS
        assert final["critere"] == "meilleure epoch en validation" and final["n_images_test"] == 5
        historique = [json.loads(l) for l in (sortie / f"sans-{sujet}" / "historique.jsonl").open(encoding="utf-8")]
        assert final["epoch_retenue"] == max(historique, key=lambda h: h["val_top1"])["epoch"]
    resume = lire(sortie / "resume.json")
    assert resume["mode"] == "personne jamais vue" and resume["moyenne_sujets"]["top1"]["n"] == 4
    assert lire(sortie / "config.json")["mode"] == "inter-sujets"


def test_personne_jamais_vue_reprise_identique(eeg1, tmp_path):
    options = ("--sujets", *SUJETS, "--inter-sujets", "--sujets-testes", "sub-03")
    (tmp_path / "continu").mkdir()
    (tmp_path / "coupe").mkdir()
    lancer(eeg1, tmp_path / "continu", *options)
    lancer(eeg1, tmp_path / "coupe", *options, "--arret-apres-epochs", "1")
    lancer(eeg1, tmp_path / "coupe", *options)
    a, b = (lire(tmp_path / d / "calcul" / "sans-sub-03" / "final.json") for d in ("continu", "coupe"))
    assert a["test_essais_moyennes"] == b["test_essais_moyennes"] and a["epoch_retenue"] == b["epoch_retenue"]


def test_modele_commun_et_par_personne(eeg1, tmp_path):
    for mode in ("commun", "seul"):
        (tmp_path / mode).mkdir()
    sortie = lancer(eeg1, tmp_path / "commun", "--sujets", *SUJETS, "--multi-sujets")
    assert set(lire(sortie / "commun" / "final.json")["par_sujet"]) == set(SUJETS)
    # sans validation, avec les données gardées en mémoire vive
    sortie = lancer(eeg1, tmp_path / "seul", "--sujets", "sub-05",
                    config=configuration(concepts_validation=0, donnees_sur_gpu=False))
    assert lire(sortie / "sub-05" / "final.json")["critere"] == "dernière epoch"


def test_options_incoherentes_refusees(eeg1, tmp_path):
    for options in (("--sujets", "sub-02", "sub-03", "--inter-sujets"),          # pas assez de personnes
                    ("--sujets", *SUJETS, "--inter-sujets", "--multi-sujets"),
                    ("--sujets", *SUJETS, "--sujets-testes", "sub-02"),
                    ("--sujets", *SUJETS, "--inter-sujets", "--sujets-testes", "sub-30")):
        with pytest.raises(SystemExit):
            lancer(eeg1, tmp_path, *options)


def test_configuration_du_depot():
    cfg = json.loads(open("configs/atm_eeg1.json", encoding="utf-8").read())
    from src.models.atm import ATM, ConfigATM, indice_sujet
    modele = ATM(ConfigATM(**cfg["modele"], n_canaux=62, n_temps=151))
    numeros = torch.tensor([indice_sujet(e1.SUJETS[0]), indice_sujet(e1.SUJETS[-1])])
    assert modele(torch.randn(2, 62, 151), numeros).shape == (2, 1024)
    assert len(e1.SUJETS) == 16
