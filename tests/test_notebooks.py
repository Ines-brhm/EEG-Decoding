"""Les notebooks versionnés doivent être propres : sans sorties, sans accès, et du Python valide."""
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted(Path("notebooks").glob("*.ipynb"))


@pytest.mark.parametrize("chemin", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_sans_sorties_et_valide(chemin):
    notebook = json.loads(chemin.read_text(encoding="utf-8"))
    for i, cellule in enumerate(notebook["cells"]):
        source = "".join(cellule["source"])
        assert "token=" not in source and "/user/" not in source, f"cellule {i} : adresse ou accès"
        if cellule["cell_type"] != "code":
            continue
        assert cellule["outputs"] == [], f"cellule {i} : vider les sorties avant de commiter"
        assert cellule["execution_count"] is None, f"cellule {i} : vider les sorties avant de commiter"
        compile(source, f"{chemin.name}[{i}]", "exec")


def test_il_y_a_des_notebooks():
    assert NOTEBOOKS
