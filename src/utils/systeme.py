"""État de la machine (GPU, CPU, mémoire, disque) sans passer par torch.

Utilisé par le notebook de déploiement : le noyau du notebook ne doit pas réserver
de mémoire GPU, on interroge donc nvidia-smi plutôt que torch.cuda.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path


def _nvidia_smi(*arguments: str) -> str | None:
    try:
        return subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True,
                              timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def lire_csv(texte: str) -> list[list[str]]:
    return [[c.strip() for c in ligne.split(",")] for ligne in texte.strip().splitlines() if ligne.strip()]


def nombre(texte: str) -> int | None:
    """« 18432 » → 18432 ; « [N/A] » (valeur que nvidia-smi ne connaît pas) → None."""
    try:
        return int(float(texte))
    except ValueError:
        return None


def gpus(sortie: str | None = None) -> list[dict]:
    """Liste des GPU : nom, mémoire utilisée / totale (Mo), utilisation (%)."""
    if sortie is None:
        sortie = _nvidia_smi("--query-gpu=name,memory.used,memory.total,utilization.gpu",
                             "--format=csv,noheader,nounits")
    if not sortie:
        return []
    return [{"nom": nom, "memoire_utilisee_mo": nombre(utilise), "memoire_totale_mo": nombre(total),
             "utilisation_pct": nombre(util)} for nom, utilise, total, util in lire_csv(sortie)]


def processus_gpu(sortie: str | None = None) -> list[dict]:
    if sortie is None:
        sortie = _nvidia_smi("--query-compute-apps=pid,process_name,used_memory",
                             "--format=csv,noheader,nounits")
    if not sortie:
        return []
    return [{"pid": nombre(pid), "nom": nom, "memoire_mo": nombre(memoire)}
            for pid, nom, memoire in lire_csv(sortie)]


def _go(mo: int | None) -> str:
    return "?" if mo is None else f"{mo / 1024:.1f}"


def quota_cpu(texte: str) -> float | None:
    """Contenu de /sys/fs/cgroup/cpu.max (« max 100000 » ou « 400000 100000 ») → nombre de CPU."""
    morceaux = texte.split()
    if len(morceaux) != 2 or morceaux[0] == "max":
        return None
    return int(morceaux[0]) / int(morceaux[1])


def memoire_disponible_go(meminfo: str) -> float | None:
    trouve = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
    return int(trouve.group(1)) / 2**20 if trouve else None


def resume_machine(dossier_donnees: Path | None = None) -> dict:
    infos = {"gpus": gpus(), "processus_gpu": processus_gpu()}
    infos["cpu_utilisables"] = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    try:
        infos["quota_cpu"] = quota_cpu(Path("/sys/fs/cgroup/cpu.max").read_text())
    except OSError:
        infos["quota_cpu"] = None
    try:
        infos["ram_disponible_go"] = round(memoire_disponible_go(Path("/proc/meminfo").read_text()), 1)
    except (OSError, TypeError):
        infos["ram_disponible_go"] = None
    try:
        infos["shm_libre_go"] = round(shutil.disk_usage("/dev/shm").free / 1e9, 2)
    except OSError:
        infos["shm_libre_go"] = None
    cible = Path(dossier_donnees) if dossier_donnees else Path.home()
    while not cible.exists():
        cible = cible.parent
    infos["disque_libre_go"] = round(shutil.disk_usage(cible).free / 1e9, 1)
    return infos


def afficher_machine(infos: dict) -> None:
    if infos["gpus"]:
        for g in infos["gpus"]:
            print(f"GPU : {g['nom']}, {_go(g['memoire_utilisee_mo'])} / {_go(g['memoire_totale_mo'])} Go "
                  f"utilisés, activité {g['utilisation_pct']} %")
    else:
        print("GPU : nvidia-smi ne répond pas")
    if infos["processus_gpu"]:
        print("Calculs en cours sur le GPU :")
        for p in infos["processus_gpu"]:
            print(f"  PID {p['pid']} : {p['nom']} ({_go(p['memoire_mo'])} Go)")
    else:
        print("Calculs en cours sur le GPU : aucun")
    quota = "pas de quota" if infos["quota_cpu"] is None else f"quota {infos['quota_cpu']:.0f}"
    print(f"CPU : {infos['cpu_utilisables']} utilisables ({quota})")
    print(f"RAM disponible : {infos['ram_disponible_go']} Go")
    print(f"/dev/shm libre : {infos['shm_libre_go']} Go")
    print(f"Disque libre : {infos['disque_libre_go']} Go")
