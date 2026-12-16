import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.utils import jobs, systeme

linux = pytest.mark.skipif(not os.path.exists("/proc/self/cmdline"),
                           reason="suivi des processus par /proc : Linux seulement (serveur)")


def test_fichier_pid_absent_ou_illisible(tmp_path):
    assert jobs.processus_actif(tmp_path / "absent.pid") is None
    (tmp_path / "abime.pid").write_text("pas du json")
    assert jobs.processus_actif(tmp_path / "abime.pid") is None
    job = jobs.Job("x", tmp_path)
    assert jobs.etat(job) == "jamais lancé"
    assert jobs.fin_journal(job) == "(pas encore de journal)"


def test_commande_python():
    assert jobs.commande_python("src.training.train_retrieval", "--a", "1") == [
        sys.executable, "-u", "-m", "src.training.train_retrieval", "--a", "1"]


@linux
def test_lancer_suivre_arreter(tmp_path):
    job = jobs.Job("essai", tmp_path / "calculs")
    code = "import time; print('[démarrage] ok', flush=True); time.sleep(60)"
    pid = jobs.lancer(job, [sys.executable, "-u", "-c", code], depot=tmp_path)
    assert jobs.attendre_demarrage(job, delai_s=30)
    assert jobs.processus_actif(job.fichier_pid) == pid
    assert jobs.lancer(job, [sys.executable, "-c", code], depot=tmp_path) == pid   # pas de second lancement
    assert "en cours" in jobs.etat(job)
    assert json.loads(job.fichier_pid.read_text())["commande"][-1] == code
    assert jobs.arreter(job)
    assert jobs.processus_actif(job.fichier_pid) is None
    assert jobs.etat(job) == "arrêté ou terminé"


@linux
def test_plantage_au_demarrage(tmp_path):
    job = jobs.Job("plante", tmp_path)
    jobs.lancer(job, [sys.executable, "-c", "raise SystemExit('erreur volontaire')"], depot=tmp_path)
    assert not jobs.attendre_demarrage(job, delai_s=30)
    assert "erreur volontaire" in jobs.fin_journal(job)


@linux
def test_pid_reattribue_non_reconnu(tmp_path):
    fichier = tmp_path / "x.pid"
    fichier.write_text(json.dumps({"pid": os.getpid(), "marqueur": "src.un_autre_module"}))
    assert jobs.processus_actif(fichier) is None


@linux
def test_processus_vivant_ignore_les_zombies():
    assert jobs.processus_vivant(os.getpid(), "pytest")
    assert not jobs.processus_vivant(os.getpid(), "src.un_autre_module")
    enfant = subprocess.Popen([sys.executable, "-c", "pass"])
    for _ in range(100):                      # l'enfant se termine sans être ramassé : zombie
        if Path(f"/proc/{enfant.pid}/stat").read_text().split(")")[-1].split()[0] == "Z":
            break
        time.sleep(0.05)
    assert Path(f"/proc/{enfant.pid}").exists()
    assert not jobs.processus_vivant(enfant.pid)
    enfant.wait()
    assert not jobs.processus_vivant(enfant.pid)


def test_lecture_nvidia_smi():
    gpus = systeme.gpus("Quadro RTX 6000, 18432, 24576, 97\n")
    assert gpus == [{"nom": "Quadro RTX 6000", "memoire_utilisee_mo": 18432,
                     "memoire_totale_mo": 24576, "utilisation_pct": 97}]
    assert systeme.processus_gpu("1234, python, 18000\n") == [{"pid": 1234, "nom": "python", "memoire_mo": 18000}]
    assert systeme.gpus("") == []


def test_quota_cpu_et_memoire():
    assert systeme.quota_cpu("max 100000") is None
    assert systeme.quota_cpu("400000 100000") == 4
    assert systeme.memoire_disponible_go("MemTotal: 1 kB\nMemAvailable:  2097152 kB\n") == 2.0


def test_resume_machine_ne_plante_pas(tmp_path):
    infos = systeme.resume_machine(tmp_path / "pas" / "encore" / "cree")
    assert infos["disque_libre_go"] > 0
    systeme.afficher_machine(infos)
