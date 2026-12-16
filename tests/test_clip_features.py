import zlib

import pytest
import torch

from src.preprocessing.clip_features import PROMPT, extraire_features, nom_fichier_features
from tests.conftest import creer_images


class EncodeurFactice:
    """Remplace CLIP : un vecteur déterministe par image (selon son nom) et par texte."""

    def __init__(self):
        self.textes = []

    @staticmethod
    def _vecteur(cle: str) -> torch.Tensor:
        g = torch.Generator().manual_seed(zlib.crc32(cle.encode()))
        v = torch.randn(8, generator=g)
        return v / v.norm()

    def encoder_images(self, chemins):
        return torch.stack([self._vecteur(c.parent.name + "/" + c.name) for c in chemins])

    def encoder_textes(self, textes):
        self.textes.extend(textes)
        return torch.stack([self._vecteur(t) for t in textes])


def test_features_dans_l_ordre_des_essais(tmp_path):
    creer_images(tmp_path / "training_images", n_concepts=3, n_images=4, prefixe="train")
    creer_images(tmp_path / "test_images", n_concepts=2, n_images=1, prefixe="test")
    encodeur = EncodeurFactice()
    f = extraire_features(tmp_path, encodeur, taille_lot=5)

    assert f["train_img"].shape == (12, 8) and f["test_img"].shape == (2, 8)
    assert f["train_txt"].shape == (3, 8) and f["test_txt"].shape == (2, 8)
    assert f["train_fichiers"][:5] == [
        "training_images/00001_train_concept_0/img_00.jpg", "training_images/00001_train_concept_0/img_01.jpg",
        "training_images/00001_train_concept_0/img_02.jpg", "training_images/00001_train_concept_0/img_03.jpg",
        "training_images/00002_train_concept_1/img_00.jpg"]
    assert f["test_concepts"] == ["00001_test_concept_0", "00002_test_concept_1"]
    assert PROMPT.format("train concept 0") in encodeur.textes
    torch.testing.assert_close(f["train_img"][4], EncodeurFactice._vecteur("00002_train_concept_1/img_00.jpg"))


def test_refuse_un_nombre_d_images_irregulier(tmp_path):
    creer_images(tmp_path / "training_images", n_concepts=2, n_images=3, prefixe="train")
    creer_images(tmp_path / "test_images", n_concepts=2, n_images=1, prefixe="test")
    (tmp_path / "training_images" / "00003_train_concept_2").mkdir()
    (tmp_path / "training_images" / "00003_train_concept_2" / "seule.jpg").write_bytes(
        (tmp_path / "training_images" / "00001_train_concept_0" / "img_00.jpg").read_bytes())
    with pytest.raises(ValueError, match="même nombre"):
        extraire_features(tmp_path, EncodeurFactice())


def test_nom_du_fichier():
    assert nom_fichier_features("ViT-H-14", "laion2b_s32b_b79k") == "clip_vit-h-14_laion2b_s32b_b79k.pt"
