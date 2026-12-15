"""Run the network-flow preparation pipeline from the repository root."""

from __future__ import annotations

import json
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from guardian import config as cfg
from guardian.cleaning import run_cleaning
from guardian.enrichment import run_enrichment
from guardian.integration import run_integration
from guardian.robustness import run_robustness
from guardian.selection import run_selection
from guardian.training import run_training
from guardian.transformation import run_transformation

BUILD = cfg.ROOT / "build"


def save_figures(graph_number: int) -> int:
    """Write all open figures to build and plots, then close them."""
    cfg.PLOTS.mkdir(parents=True, exist_ok=True)
    figure_numbers = plt.get_fignums()
    for figure_number in figure_numbers:
        graph_number += 1
        filename = f"graph_{graph_number:02d}.png"
        plt.figure(figure_number)
        for output_directory in (BUILD, cfg.PLOTS):
            plt.savefig(
                output_directory / filename,
                dpi=120,
                bbox_inches="tight",
            )
    plt.close("all")
    return graph_number


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)

    stages: list[tuple[str, Callable[[], object]]] = [
        ("cleaning", run_cleaning),
        ("transformation", run_transformation),
        ("integration", run_integration),
        ("enrichment", run_enrichment),
        ("selection", run_selection),
        ("training", run_training),
        ("robustness", run_robustness),
    ]
    completed_stages: list[str] = []
    graph_number = 0
    for stage_name, run_stage in stages:
        print(f"Running {stage_name} stage...")
        run_stage()
        graph_number = save_figures(graph_number)
        completed_stages.append(stage_name)

    manifest: dict[str, object] = {
        "status": "success",
        "stages": completed_stages,
        "graphs": sorted(path.name for path in BUILD.glob("graph_*.png")),
        "plot_directory": str(cfg.PLOTS.relative_to(cfg.ROOT)),
        "processed_outputs": sorted(path.name for path in cfg.DATA_PROCESSED.iterdir()),
        "model_outputs": sorted(path.name for path in cfg.MODELS.iterdir()),
    }
    (BUILD / "pipeline_success.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
