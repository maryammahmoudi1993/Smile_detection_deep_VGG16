"""A guard against stale numbers: the accuracies quoted in the README must be the ones printed in the executed notebook 02."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _printed_text(notebook):
    notebook = json.loads((ROOT / "notebooks" / notebook).read_text())
    chunks = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                chunks.append("".join(output["text"]))
    return "\n".join(chunks)


def test_readme_results_match_the_stored_notebook_output():
    printed = _printed_text("02_transfer_learning_with_vgg16_step_by_step.ipynb")
    readme = (ROOT / "README.md").read_text()
    for value in ("85.3%", "76.0%", "80.0%", "91.0%", "80.9% to 88.9%", "70.9% to 80.5%", "75.1% to 84.1%", "87.2% to 93.7%", "+5.7%"):
        assert value in printed, f"{value} is not in the notebook output"
    for value in ("85.3%", "76.0%", "80.0%", "91.0%", "80.9% to 88.9%", "70.9% to 80.5%", "75.1% to 84.1%", "87.2% to 93.7%", "+5.7 points"):
        assert value in readme, f"{value} is not in the README"


def test_no_picture_of_a_person_is_saved_in_the_assets():
    allowed = {"01_split.png", "01_mean_faces.png", "02_conclusion.png", "02_curves.png", "02_vgg16_idea.png"}
    assert {p.name for p in (ROOT / "assets").glob("*.png")} <= allowed
