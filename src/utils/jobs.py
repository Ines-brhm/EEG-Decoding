"""Lancer, suivre et arrêter un long calcul en arrière-plan depuis un notebook.

Le calcul tourne dans un processus séparé, dans sa propre session : il continue si
VS Code se ferme ou si le noyau redémarre, mais pas si l'instance s'arrête. Chaque
calcul doit donc pouvoir reprendre : on relance simplement la même cellule.

Pour chaque calcul nommé (par ex. « entrainement »), le dossier des calculs contient :
    <nom>.log   le journal (sortie du programme)
    <nom>.pid   le numéro du processus et la commande, pour savoir s'il tourne encore

Ce module n'importe pas torch : le noyau du notebook ne doit pas toucher au GPU.
Le suivi et l'arrêt s'appuient sur /proc et les groupes de processus (Linux).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ENV_CALCUL = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
}


@dataclass
class Job:
    nom: str
    dossier: Path

    @property
    def journal(self) -> Path:
        return Path(self.dossier) / f"{self.nom}.log"

    @property
    def fichier_pid(self) -> Path:
        return Path(self.dossier) / f"{self.nom}.pid"


def lire_pid(fichier_pid: Path) -> dict | None:
    try:
        return json.loads(Path(fichier_pid).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def processus_vivant(pid: int, marqueur: str = "") -> bool:
    """Vrai si le processus `pid` tourne et que sa ligne de commande contient `marqueur`.

    Un PID qui existe ne suffit pas : un processus terminé mais pas encore ramassé
    (« zombie ») garde son PID, et un numéro de processus peut être réattribué.
    """
    try:
        commande = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        statut = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    if statut.split(")")[-1].split()[0] == "Z":   # processus terminé, pas encore ramassé
        return False
    return bool(commande.strip()) and marqueur in commande


def processus_actif(fichier_pid: Path) -> int | None:
    """PID du calcul s'il tourne encore, sinon None.

    On vérifie dans /proc/<pid>/cmdline que le processus est bien celui qu'on a lancé
    (un numéro de processus peut être réattribué après la fin d'un calcul).
    """
    infos = lire_pid(fichier_pid)
    try:
        pid, marqueur = int(infos["pid"]), str(infos.get("marqueur", ""))
    except (KeyError, TypeError, ValueError):
        return None
    return pid if processus_vivant(pid, marqueur) else None


def fin_journal(job: Job, n: int = 20) -> str:
    try:
        lignes = job.journal.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(pas encore de journal)"
    return "\n".join(lignes[-n:])


def lancer(job: Job, commande: list[str], depot: Path, env_extra: dict | None = None) -> int:
    """Lance `commande` en arrière-plan (sauf si ce calcul tourne déjà) et renvoie son PID."""
    pid = processus_actif(job.fichier_pid)
    if pid:
        print(f"« {job.nom} » tourne déjà (PID {pid}) : rien n'est relancé.")
        return pid
    Path(job.dossier).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **ENV_CALCUL, **(env_extra or {}))
    with open(job.journal, "a", encoding="utf-8") as f:
        f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} lancement : {' '.join(commande)}\n")
    with open(job.journal, "ab") as sortie:
        processus = subprocess.Popen(commande, stdout=sortie, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, cwd=depot, env=env,
                                     start_new_session=True)
    marqueur = next((a for a in commande if a.startswith("src.")), commande[-1])
    job.fichier_pid.write_text(json.dumps({
        "pid": processus.pid, "marqueur": marqueur, "commande": commande,
        "debut": datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False), encoding="utf-8")
    print(f"« {job.nom} » lancé (PID {processus.pid}). Journal : {job.journal}")
    return processus.pid


def attendre_demarrage(job: Job, delai_s: float = 600, motif: str = "[démarrage]") -> bool:
    """Attend la ligne `motif` dans le journal, ou la fin prématurée du calcul.

    Renvoie True si le calcul a bien démarré (ou est déjà terminé sans erreur).
    """
    infos = lire_pid(job.fichier_pid) or {}
    debut_lancement = infos.get("debut", "")
    limite = time.time() + delai_s
    while time.time() < limite:
        texte = job.journal.read_text(encoding="utf-8", errors="replace") if job.journal.exists() else ""
        dernier = texte.rsplit("===== ", 1)[-1]          # partie du journal depuis le dernier lancement
        if motif in dernier:
            print(fin_journal(job))
            return True
        if processus_actif(job.fichier_pid) is None:
            print(fin_journal(job, 40))
            termine = "[terminé]" in dernier
            print("\n" + ("Le calcul est déjà terminé." if termine
                          else "Le calcul s'est arrêté avant de démarrer : voir le journal ci-dessus."))
            return termine
        time.sleep(2)
    print(fin_journal(job))
    print(f"\nPas de ligne « {motif} » après {delai_s:.0f} s (lancé à {debut_lancement}) : "
          "le calcul tourne peut-être encore, relancer la cellule de suivi.")
    return False


def arreter(job: Job) -> bool:
    """Arrête le calcul (SIGTERM à tout son groupe de processus). Ne touche qu'à nos calculs."""
    pid = processus_actif(job.fichier_pid)
    if pid is None:
        print(f"« {job.nom} » ne tourne pas : rien à arrêter.")
        return False
    os.killpg(pid, signal.SIGTERM)
    for _ in range(30):
        if processus_actif(job.fichier_pid) is None:
            print(f"« {job.nom} » arrêté (PID {pid}).")
            return True
        time.sleep(1)
    print(f"« {job.nom} » (PID {pid}) ne s'est pas encore arrêté : revérifier dans un moment.")
    return False


def etat(job: Job) -> str:
    pid = processus_actif(job.fichier_pid)
    infos = lire_pid(job.fichier_pid)
    if pid:
        return f"en cours (PID {pid}, lancé le {infos.get('debut', '?')})"
    if infos is None:
        return "jamais lancé"
    return "arrêté ou terminé"


def commande_python(module: str, *arguments: str) -> list[str]:
    """Commande pour lancer un module du dépôt avec le Python du noyau."""
    return [sys.executable, "-u", "-m", module, *arguments]
