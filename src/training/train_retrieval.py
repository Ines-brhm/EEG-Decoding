"""Entraînement contrastif EEG ↔ images, puis identification de l'image vue parmi les
200 images de test de THINGS-EEG2 (tâche « zero-shot » : ces 200 concepts ne sont
jamais vus pendant l'entraînement).

Deux façons d'entraîner :
- **un modèle par sujet** (par défaut, « intra-sujet ») : entraînement et test sur la même
  personne, un modèle pour chaque sujet de --sujets ;
- **un modèle commun** (--multi-sujets) : un seul modèle entraîné sur les essais de tous les
  sujets de --sujets mélangés. Chaque essai garde l'indice de son sujet, que le modèle reçoit
  sous la forme d'un « mot du sujet » (voir src/models/atm.py). Le modèle est ensuite testé
  sur les 200 images de test de chaque sujet.

Pour chaque modèle :
1. chaque essai d'entraînement (une répétition = un exemple) passe dans l'encodeur EEG ;
2. la perte contrastive rapproche sa sortie du vecteur CLIP de l'image vue (poids 0,99)
   et du vecteur CLIP du nom du concept (poids 0,01), comme ATM ;
3. à chaque epoch, on mesure le top-1 / top-5 parmi 200 sur le test (essais moyennés
   sur les 80 répétitions, moyenne sur les sujets) : c'est un suivi, il ne sert pas à
   choisir le modèle ;
4. à la fin, on évalue la dernière epoch (ou, avec un jeu de validation, la meilleure
   epoch en validation) : 200, 100, 50, 10, 4 et 2 candidates, essais moyennés et essais
   isolés, pour chaque sujet.

Usage (depuis la racine du dépôt) :

    python -m src.training.train_retrieval --config configs/atm.json \\
        --donnees ~/datasets/things-eeg2 --sortie models/atm/intra-sujet --sujets sub-01

    python -m src.training.train_retrieval --config configs/atm.json \\
        --donnees ~/datasets/things-eeg2 --sortie models/atm/multi-sujets --sujets tous --multi-sujets

Relancer la même commande reprend le calcul là où il s'était arrêté (fichier
dernier.pt de chaque modèle). Les modèles déjà terminés sont sautés.

Fichiers écrits dans --sortie (<modèle> = le sujet, ou « commun » avec --multi-sujets) :
    config.json        configuration utilisée (identique à chaque reprise)
    progression.json   état courant, pour le suivi depuis le notebook
    resume.json        résultats finaux de chaque sujet + moyenne et écart-type
    <modèle>/historique.jsonl   une ligne par epoch
    <modèle>/dernier.pt         point de reprise (modèle, optimiseur, aléas)
    <modèle>/meilleur.pt        meilleur modèle en validation (si validation)
    <modèle>/final.json         résultats finaux (modèle commun : un bloc par sujet)
    <modèle>/modele_final.pt    poids du modèle évalué
    <modèle>/embeddings_test.pt sorties EEG moyennées sur le test (200, D) ;
                                modèle commun : un tableau par sujet
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.acquisition.things_eeg2 import SUJETS, charger_eeg, eeg_pret, lire_description
from src.evaluation.retrieval import precision_k_parmi, precision_topk, similarites
from src.models.atm import ATM, ConfigATM, compter_parametres, indice_sujet
from src.models.losses import perte_contrastive

DEPOT = Path(__file__).resolve().parents[2]
NOM_COMMUN = "commun"


def journal(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def ecrire_json(chemin: Path, contenu) -> None:
    temporaire = chemin.with_name(chemin.name + ".partiel")
    temporaire.write_text(json.dumps(contenu, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporaire, chemin)


def sauver_torch(chemin: Path, contenu) -> None:
    temporaire = chemin.with_name(chemin.name + ".partiel")
    torch.save(contenu, temporaire)
    os.replace(temporaire, chemin)


def version_du_code() -> str:
    try:
        commit = subprocess.run(["git", "-C", str(DEPOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        modifie = subprocess.run(["git", "-C", str(DEPOT), "status", "--porcelain", "--", "src", "configs"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
        return (commit or "inconnu") + (" (modifié localement)" if modifie else "")
    except (OSError, subprocess.SubprocessError):
        return "inconnu"


# --------------------------------------------------------------------------- données

@dataclass
class DonneesSujet:
    x_train: np.ndarray | None     # (N, canaux, temps) : une répétition = un exemple
                                   # (vidé une fois recopié dans le Groupe)
    img_train: np.ndarray          # (N,) indice de l'image vue
    x_test_moyen: torch.Tensor     # (200, canaux, temps) : moyenne des répétitions
    x_test: np.ndarray             # (200, répétitions, canaux, temps), lu à la demande
    x_val_moyen: torch.Tensor | None
    img_val: np.ndarray | None


def preparer_donnees(racine: Path, sujet: str, images_par_concept: int,
                     concepts_validation: int, graine: int) -> DonneesSujet:
    train = charger_eeg(racine, sujet, "train")
    n_images, n_rep, n_canaux, n_temps = train.shape
    images = np.arange(n_images)
    x_val, img_val = None, None
    if concepts_validation > 0:
        n_concepts = n_images // images_par_concept
        tirage = np.random.default_rng(graine).choice(n_concepts, concepts_validation, replace=False)
        val = np.isin(images // images_par_concept, tirage)
        img_val = np.sort(tirage) * images_par_concept          # 1re image de chaque concept
        x_val = torch.from_numpy(np.asarray(train[img_val], dtype=np.float32).mean(axis=1))
        images = images[~val]
    x_train = np.asarray(train[images]).reshape(-1, n_canaux, n_temps)
    test = charger_eeg(racine, sujet, "test")
    return DonneesSujet(
        x_train=x_train,
        img_train=np.repeat(images, n_rep),
        x_test_moyen=torch.from_numpy(test.mean(axis=1, dtype=np.float32)),
        x_test=test,
        x_val_moyen=x_val,
        img_val=img_val,
    )


@dataclass
class Groupe:
    """Les essais d'entraînement d'un ou plusieurs sujets, réunis dans un même tableau."""
    sujets: list[str]
    x_train: np.ndarray            # (N, canaux, temps), tous sujets confondus
    img_train: np.ndarray          # (N,) indice de l'image vue
    sujet_train: np.ndarray        # (N,) indice du sujet de chaque essai (sub-01 → 0)
    par_sujet: dict[str, DonneesSujet]   # test et validation de chaque sujet
    img_val: np.ndarray | None     # images de validation (les mêmes pour tous les sujets)


def preparer_groupe(racine: Path, sujets: list[str], images_par_concept: int,
                    concepts_validation: int, graine: int) -> Groupe:
    """Réunit les essais d'entraînement de `sujets`, chacun marqué de son sujet.

    Les sujets sont chargés l'un après l'autre et recopiés dans un tableau réservé à l'avance :
    la mémoire nécessaire reste celle du tableau final plus un sujet (environ 2 Go par sujet
    de THINGS-EEG2 en float16). Les concepts de validation sont tirés avec la même graine,
    donc identiques pour tous les sujets : aucun sujet n'apprend un concept de validation.
    """
    tableaux = {s: charger_eeg(racine, s, "train") for s in sujets}
    if len({t.shape for t in tableaux.values()}) > 1:
        raise ValueError("Les sujets n'ont pas le même format d'EEG d'entraînement : "
                         + ", ".join(f"{s} {t.shape}" for s, t in tableaux.items()))
    type_commun = np.result_type(*(t.dtype for t in tableaux.values()))
    del tableaux

    x = img = suj = img_val = None
    par_sujet = {}
    for k, sujet in enumerate(sujets):
        d = preparer_donnees(racine, sujet, images_par_concept, concepts_validation, graine)
        n = len(d.x_train)
        if x is None:
            x = np.empty((n * len(sujets), *d.x_train.shape[1:]), dtype=type_commun)
            img = np.tile(d.img_train, len(sujets))
            suj = np.empty(n * len(sujets), dtype=np.int64)
            img_val = d.img_val
        elif not np.array_equal(d.img_train, img[:n]):
            raise ValueError(f"{sujet} : images d'entraînement différentes de celles de {sujets[0]}")
        x[k * n:(k + 1) * n] = d.x_train
        suj[k * n:(k + 1) * n] = indice_sujet(sujet)
        d.x_train = None
        par_sujet[sujet] = d
    return Groupe(sujets=list(sujets), x_train=x, img_train=img, sujet_train=suj,
                  par_sujet=par_sujet, img_val=img_val)


def charger_features(chemin: Path) -> dict:
    features = torch.load(chemin, map_location="cpu", weights_only=True)
    for cle in ("train_img", "test_img", "train_txt", "test_txt"):
        features[cle] = features[cle].float()
    return features


# --------------------------------------------------------------------------- modèle

def choisir_device(nom: str = "auto") -> torch.device:
    """« auto » : le GPU s'il y en a un, sinon le CPU.

    Un GPU est toujours désigné avec son numéro (« cuda:0 ») : certaines fonctions de
    torch.cuda, comme set_per_process_memory_fraction, refusent « cuda » tout court.
    """
    if nom == "auto":
        nom = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(nom)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def choisir_precision(device: torch.device, demande: str) -> torch.dtype | None:
    """bfloat16 si le GPU le gère (capacité ≥ 8, A6000), sinon float16 (RTX 6000)."""
    if device.type != "cuda" or demande == "fp32":
        return None
    if demande == "bf16" or (demande == "auto" and torch.cuda.get_device_capability(device)[0] >= 8):
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def encoder(modele: ATM, x, sujet: int, device: torch.device, precision, taille_lot: int = 500) -> torch.Tensor:
    modele.eval()
    sorties = []
    for i in range(0, len(x), taille_lot):
        lot = x[i:i + taille_lot]
        if not isinstance(lot, torch.Tensor):
            lot = torch.from_numpy(np.array(lot, dtype=np.float32))   # copie : le tableau lu sur disque est en lecture seule
        lot = lot.to(device).float()
        sujets = torch.full((len(lot),), sujet, dtype=torch.long, device=device)
        with torch.autocast(device.type, dtype=precision or torch.float32, enabled=precision is not None):
            sorties.append(modele(lot, sujets).float())
    return torch.cat(sorties)


def scores_par_sujet(modele: ATM, entrees: dict[str, torch.Tensor], cibles_img: torch.Tensor,
                     device: torch.device, precision, prefixe: str) -> dict:
    """top-1 / top-5 de chaque sujet, puis leur moyenne (clés « <prefixe>_top1 », …).

    Avec plusieurs sujets, le détail par sujet est ajouté (« <prefixe>_top1_par_sujet »).
    """
    cibles = torch.arange(len(cibles_img), device=device)
    par_sujet = {s: precision_topk(similarites(encoder(modele, x, indice_sujet(s), device, precision),
                                               cibles_img), cibles)
                 for s, x in entrees.items()}
    mesures = {f"{prefixe}_{k}": round(float(np.mean([p[k] for p in par_sujet.values()])), 4)
               for k in next(iter(par_sujet.values()))}
    if len(par_sujet) > 1:
        mesures[f"{prefixe}_top1_par_sujet"] = {s: round(p["top1"], 4) for s, p in par_sujet.items()}
    return mesures


def evaluation_finale(modele: ATM, donnees: DonneesSujet, img_test: torch.Tensor, sujet: int,
                      device: torch.device, precision, cfg_eval: dict) -> tuple[dict, torch.Tensor]:
    n_test = len(img_test)
    cibles = torch.arange(n_test, device=device)
    eeg_moyen = encoder(modele, donnees.x_test_moyen, sujet, device, precision)
    sim = similarites(eeg_moyen, img_test)
    ks = sorted({k for k in cfg_eval["k_parmi"] if 2 <= k <= n_test} | {n_test})
    moyenne = {str(k): precision_k_parmi(sim, cibles, k, tirages=cfg_eval["tirages"],
                                         graine=cfg_eval.get("graine", 0))
               for k in ks}

    n_img, n_rep = donnees.x_test.shape[:2]
    essais = donnees.x_test.reshape(n_img * n_rep, *donnees.x_test.shape[2:])
    eeg_essais = encoder(modele, essais, sujet, device, precision)
    unique = precision_topk(similarites(eeg_essais, img_test), cibles.repeat_interleave(n_rep))
    resultats = {
        "n_images_test": n_test,
        "test_essais_moyennes": moyenne,
        "test_essai_unique": unique,
        "repetitions_test": int(n_rep),
        "hasard": {"top1": 1 / n_test, "top5": min(5, n_test) / n_test},
    }
    return resultats, eeg_moyen.cpu()


# --------------------------------------------------------------------------- entraînement

class Progression:
    """Écrit progression.json : ce que la cellule de suivi du notebook affiche."""

    def __init__(self, dossier: Path, modeles: list[str], epochs: int, sujets: list[str]):
        self.chemin = dossier / "progression.json"
        self.modeles, self.epochs, self.sujets = modeles, epochs, sujets
        self.durees: list[float] = []

    def ecrire(self, modele: str, epoch: int, **infos) -> None:
        restants = (self.epochs - epoch) + self.epochs * (len(self.modeles) - self.modeles.index(modele) - 1)
        moyenne = sum(self.durees[-10:]) / len(self.durees[-10:]) if self.durees else None
        ecrire_json(self.chemin, {
            "sujet": modele, "sujets": self.sujets, "epoch": epoch, "epochs": self.epochs,
            "reste_estime_s": None if moyenne is None else round(restants * moyenne),
            "mise_a_jour": datetime.now().isoformat(timespec="seconds"), **infos,
        })


def lire_final(chemin: Path) -> dict[str, dict]:
    """Résultats par sujet d'un final.json (modèle d'un sujet ou modèle commun)."""
    final = json.loads(chemin.read_text(encoding="utf-8"))
    return final["par_sujet"] if "par_sujet" in final else {final["sujet"]: final}


def entrainer(nom: str, sujets: list[str], cfg: dict, args, features: dict, device: torch.device,
              precision, progression: Progression) -> dict[str, dict] | None:
    """Entraîne UN modèle sur les essais de `sujets` et l'évalue sur le test de chacun.

    Modèle d'un sujet : nom = le sujet. Modèle commun : nom = « commun ».
    Renvoie les résultats de chaque sujet, ou None si l'arrêt a été demandé avant la fin.
    """
    dossier = args.sortie / nom
    dossier.mkdir(parents=True, exist_ok=True)
    if (dossier / "final.json").exists():
        journal(f"{nom} : déjà terminé, sauté")
        return lire_final(dossier / "final.json")

    cfg_ent, cfg_eval = cfg["entrainement"], cfg["evaluation"]
    graine = cfg_ent["graine"]
    images_par_concept = len(features["train_img"]) // len(features["train_txt"])
    groupe = preparer_groupe(args.donnees, sujets, images_par_concept, cfg_ent["concepts_validation"], graine)
    n_canaux, n_temps = groupe.x_train.shape[1:]
    if any(len(features["test_img"]) != len(d.x_test_moyen) for d in groupe.par_sujet.values()):
        raise ValueError("Nombre d'images de test différent entre l'EEG et les features CLIP")

    torch.manual_seed(graine)
    np.random.seed(graine)
    random.seed(graine)
    cfg_modele = ConfigATM(**cfg["modele"], n_canaux=n_canaux, n_temps=n_temps,
                           dim_sortie=features["train_img"].shape[1])
    modele = ATM(cfg_modele).to(device)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=cfg_ent["lr"])
    scaler = torch.amp.GradScaler(device.type, enabled=precision == torch.float16)
    etat = {"epoch": 0, "meilleur_val": None, "epoch_meilleur_val": None, "duree_s": 0.0}

    reprise = dossier / "dernier.pt"
    if reprise.exists():
        point = torch.load(reprise, map_location=device, weights_only=False)
        modele.load_state_dict(point["modele"])
        optimiseur.load_state_dict(point["optimiseur"])
        scaler.load_state_dict(point["scaler"])
        torch.set_rng_state(point["aleas"]["torch"])
        np.random.set_state(point["aleas"]["numpy"])
        random.setstate(point["aleas"]["python"])
        if device.type == "cuda" and point["aleas"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(point["aleas"]["cuda"])
        etat = point["etat"]
        journal(f"{nom} : reprise après l'epoch {etat['epoch']}")

    img_train = features["train_img"].to(device)
    txt_train = features["train_txt"].to(device)
    img_test = features["test_img"].to(device)
    tests = {s: d.x_test_moyen for s, d in groupe.par_sujet.items()}
    validations = {s: d.x_val_moyen for s, d in groupe.par_sujet.items()} if groupe.img_val is not None else None
    img_val = img_train[torch.from_numpy(groupe.img_val).to(device)] if validations else None
    taille_lot, poids_texte, epochs = cfg_ent["taille_lot"], cfg_ent["poids_texte"], cfg_ent["epochs"]
    n_lots = len(groupe.x_train) // taille_lot
    premier = groupe.par_sujet[sujets[0]]
    journal(f"{nom} : {len(groupe.x_train)} essais d'entraînement"
            + (f" de {len(sujets)} sujets" if len(sujets) > 1 else "")
            + f" ({n_lots} lots de {taille_lot}), test {tuple(premier.x_test.shape)}"
            + (" par sujet" if len(sujets) > 1 else "")
            + (f", validation {len(groupe.img_val)} concepts" if groupe.img_val is not None else "")
            + f", modèle {compter_parametres(modele) / 1e6:.2f} M paramètres")
    if n_lots == 0:
        raise ValueError("Moins d'essais d'entraînement que la taille d'un lot")

    epochs_ce_lancement = 0
    while etat["epoch"] < epochs:
        epoch = etat["epoch"] + 1
        modele.train()
        debut = time.time()
        ordre = torch.randperm(len(groupe.x_train),
                               generator=torch.Generator().manual_seed(graine * 100_003 + epoch)).numpy()
        somme = torch.zeros((), device=device)
        for b in range(n_lots):
            idx = ordre[b * taille_lot:(b + 1) * taille_lot]
            x = torch.from_numpy(groupe.x_train[idx]).to(device, non_blocking=True).float()
            img = torch.from_numpy(groupe.img_train[idx]).to(device)
            sujets_lot = torch.from_numpy(groupe.sujet_train[idx]).to(device)
            with torch.autocast(device.type, dtype=precision or torch.float32, enabled=precision is not None):
                sortie = modele(x, sujets_lot)
            sortie = sortie.float()
            perte = ((1 - poids_texte) * perte_contrastive(sortie, img_train[img], modele.echelle_logits)
                     + poids_texte * perte_contrastive(sortie, txt_train[img // images_par_concept],
                                                       modele.echelle_logits))
            optimiseur.zero_grad(set_to_none=True)
            scaler.scale(perte).backward()
            scaler.step(optimiseur)
            scaler.update()
            somme += perte.detach()
            if epochs_ce_lancement == 0 and b == min(9, n_lots - 1) and device.type == "cuda":
                journal(f"mémoire GPU max après {b + 1} lots : "
                        f"{torch.cuda.max_memory_allocated(device) / 2**30:.2f} Go")

        perte_moyenne = (somme / n_lots).item()
        mesures = {"perte": round(perte_moyenne, 5), "echelle_logits": round(modele.echelle_logits.item(), 4)}
        mesures.update(scores_par_sujet(modele, tests, img_test, device, precision, "test"))
        if validations:
            mesures.update(scores_par_sujet(modele, validations, img_val, device, precision, "val"))
            if etat["meilleur_val"] is None or mesures["val_top1"] > etat["meilleur_val"]:
                etat["meilleur_val"], etat["epoch_meilleur_val"] = mesures["val_top1"], epoch
                sauver_torch(dossier / "meilleur.pt", modele.state_dict())

        duree = time.time() - debut
        etat["epoch"] = epoch
        etat["duree_s"] += duree
        progression.durees.append(duree)
        if device.type == "cuda":
            mesures["memoire_gpu_max_go"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        sauver_torch(reprise, {
            "modele": modele.state_dict(), "optimiseur": optimiseur.state_dict(),
            "scaler": scaler.state_dict(), "etat": etat, "config": cfg,
            "aleas": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                      "python": random.getstate(),
                      "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
        })
        with open(dossier / "historique.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch, "duree_s": round(duree, 1), **mesures}) + "\n")
        progression.ecrire(nom, epoch, **mesures, duree_epoch_s=round(duree, 1))
        journal(f"[epoch] {nom} {epoch}/{epochs} ({duree:.0f} s) perte {perte_moyenne:.4f} | "
                f"test top1 {mesures['test_top1']:.3f} top5 {mesures['test_top5']:.3f}"
                + (" (moyenne des sujets)" if len(sujets) > 1 else "")
                + (f" | val top1 {mesures['val_top1']:.3f}" if "val_top1" in mesures else ""))
        epochs_ce_lancement += 1
        if args.arret_apres_epochs and epochs_ce_lancement >= args.arret_apres_epochs:
            journal(f"{nom} : arrêt demandé après {epochs_ce_lancement} epoch(s) (--arret-apres-epochs)")
            return None

    if validations:
        modele.load_state_dict(torch.load(dossier / "meilleur.pt", map_location=device, weights_only=True))
        critere, epoch_retenue = "meilleure epoch en validation", etat["epoch_meilleur_val"]
    else:
        critere, epoch_retenue = "dernière epoch", etat["epoch"]
    par_sujet, embeddings = {}, {}
    for sujet, donnees in groupe.par_sujet.items():
        r, embeddings[sujet] = evaluation_finale(modele, donnees, img_test, indice_sujet(sujet),
                                                 device, precision, cfg_eval)
        par_sujet[sujet] = {"sujet": sujet, "epoch_retenue": epoch_retenue, "critere": critere, **r}
    commun = {
        "n_parametres": compter_parametres(modele), "duree_entrainement_s": round(etat["duree_s"]),
        "precision": str(precision).replace("torch.", "") if precision else "fp32",
        "memoire_gpu_max_go": round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        if device.type == "cuda" else None,
        "type_donnees": lire_description(args.donnees, sujets[0], "train")["type"],
        "code": version_du_code(), "date": datetime.now().isoformat(timespec="seconds"),
    }
    sauver_torch(dossier / "modele_final.pt", {"modele": modele.state_dict(), "config_modele": cfg_modele.to_dict()})
    if len(sujets) == 1:
        par_sujet[sujets[0]].update(commun)
        sauver_torch(dossier / "embeddings_test.pt", embeddings[sujets[0]])
        ecrire_json(dossier / "final.json", par_sujet[sujets[0]])
    else:
        sauver_torch(dossier / "embeddings_test.pt", embeddings)
        ecrire_json(dossier / "final.json", {"modele": nom, "sujets": sujets, "epoch_retenue": epoch_retenue,
                                             "critere": critere, **commun, "par_sujet": par_sujet})
    for sujet, r in par_sujet.items():
        n_test = r["n_images_test"]
        m = r["test_essais_moyennes"][str(n_test)]
        journal(f"[sujet terminé] {sujet}"
                + (f" (modèle {nom})" if len(sujets) > 1 else "")
                + f" : top1 {m['top1']:.3f}, top5 {m.get('top5', float('nan')):.3f} parmi {n_test} "
                f"(essai unique : top1 {r['test_essai_unique']['top1']:.3f})")
    return par_sujet


def ecrire_resume(sortie: Path, resultats: dict[str, dict], mode: str) -> None:
    def stats(valeurs):
        v = np.array(valeurs, dtype=float)
        return {"moyenne": round(float(v.mean()), 4), "ecart_type": round(float(v.std()), 4), "n": len(v)}

    resume = {"description": "identification parmi toutes les images de test : essais moyennés "
                             "sur les répétitions, et essai unique",
              "mode": mode, "sujets": {}, "moyenne_sujets": {}}
    cles = ("top1", "top5", "top1_essai_unique", "top5_essai_unique")
    for sujet, r in sorted(resultats.items()):
        toutes = r["test_essais_moyennes"][str(r["n_images_test"])]
        resume["sujets"][sujet] = {
            "n_images_test": r["n_images_test"],
            "top1": toutes["top1"],
            "top5": toutes.get("top5"),
            "top1_essai_unique": r["test_essai_unique"]["top1"],
            "top5_essai_unique": r["test_essai_unique"].get("top5"),
            "epoch_retenue": r["epoch_retenue"],
            "top1_parmi": {k: v["top1"] for k, v in r["test_essais_moyennes"].items()},
        }
    if resume["sujets"]:
        for cle in cles:
            valeurs = [s[cle] for s in resume["sujets"].values() if s[cle] is not None]
            if valeurs:
                resume["moyenne_sujets"][cle] = stats(valeurs)
    ecrire_json(sortie / "resume.json", resume)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Entraîne et évalue un encodeur EEG contrastif (ATM).")
    parser.add_argument("--config", type=Path, required=True, help="fichier JSON, par ex. configs/atm.json")
    parser.add_argument("--donnees", type=Path, required=True, help="dossier préparé par src.acquisition.things_eeg2")
    parser.add_argument("--sortie", type=Path, required=True, help="dossier du calcul (reprise automatique)")
    parser.add_argument("--sujets", nargs="+", default=["sub-01"], help="sub-01 … sub-10, ou « tous »")
    parser.add_argument("--multi-sujets", action="store_true",
                        help="un seul modèle entraîné sur les essais de tous les sujets (au lieu d'un par sujet)")
    parser.add_argument("--epochs", type=int, default=None, help="remplace le nombre d'epochs de la config")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--precision", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--fraction-memoire-gpu", type=float, default=None,
                        help="part maximale de la mémoire GPU utilisable (GPU partagé), par ex. 0.5")
    parser.add_argument("--arret-apres-epochs", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    args.donnees = args.donnees.expanduser()
    args.sortie = args.sortie.expanduser()
    sujets = SUJETS if args.sujets == ["tous"] else list(dict.fromkeys(args.sujets))
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg.pop("description", None)
    if args.epochs is not None:
        cfg["entrainement"]["epochs"] = args.epochs
    if args.multi_sujets:
        if len(sujets) < 2:
            parser.error("--multi-sujets demande au moins deux sujets")
        # noté dans config.json : un dossier de calcul ne mélange jamais les deux modes
        cfg["mode"] = "multi-sujets"
        modeles = [(NOM_COMMUN, sujets)]
    else:
        modeles = [(s, [s]) for s in sujets]

    manquants = [s for s in sujets if not (eeg_pret(args.donnees, s, "train") and eeg_pret(args.donnees, s, "test"))]
    if manquants:
        parser.error(f"données absentes pour {', '.join(manquants)} : lancer d'abord src.acquisition.things_eeg2")
    chemin_features = args.donnees / "features" / cfg["features"]
    if not chemin_features.exists():
        parser.error(f"{chemin_features} absent : lancer d'abord src.preprocessing.clip_features")

    args.sortie.mkdir(parents=True, exist_ok=True)
    chemin_config = args.sortie / "config.json"
    if chemin_config.exists():
        if json.loads(chemin_config.read_text(encoding="utf-8")) != cfg:
            parser.error(f"la configuration diffère de celle de {chemin_config} : "
                         "choisir un autre dossier --sortie pour un nouveau réglage")
    else:
        ecrire_json(chemin_config, cfg)

    device = choisir_device(args.device)
    precision = choisir_precision(device, args.precision)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if args.fraction_memoire_gpu:
            torch.cuda.set_per_process_memory_fraction(args.fraction_memoire_gpu, device)
    materiel = (f"{torch.cuda.get_device_name(device)} (sm_{''.join(map(str, torch.cuda.get_device_capability(device)))})"
                if device.type == "cuda" else "CPU")
    mode = "un modèle commun" if args.multi_sujets else "un modèle par sujet"
    journal(f"[démarrage] {', '.join(sujets)} ({mode}) sur {materiel}, précision "
            f"{str(precision).replace('torch.', '') if precision else 'fp32'}, "
            f"{cfg['entrainement']['epochs']} epochs, sortie {args.sortie}, code {version_du_code()}")

    features = charger_features(chemin_features)
    progression = Progression(args.sortie, [nom for nom, _ in modeles], cfg["entrainement"]["epochs"], sujets)
    resultats = {}
    for nom, sujets_modele in modeles:
        r = entrainer(nom, sujets_modele, cfg, args, features, device, precision, progression)
        if r is None:
            return
        resultats.update(r)
        ecrire_resume(args.sortie, resultats, mode)
    journal(f"[terminé] résultats dans {args.sortie / 'resume.json'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
