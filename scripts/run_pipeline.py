"""Run the network-flow preparation pipeline from the repository root."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from guardian import config as cfg
from guardian.cleaning import run_cleaning
from guardian.enrichment import run_enrichment
from guardian.robustness import run_robustness
from guardian.selection import run_selection
from guardian.splitting import run_splitting
from guardian.training import run_training
from guardian.transformation import run_transformation

BUILD = cfg.ROOT / "build"
MANIFEST_PATH = BUILD / "pipeline_manifest.json"


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_manifest(manifest: dict[str, object]) -> None:
    """Persist the manifest so an interrupted run never looks successful."""
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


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


Stage = tuple[str, Callable[[], object]]


def main(stages: Sequence[Stage] | None = None) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    stage_list: Sequence[Stage] = (
        stages
        if stages is not None
        else [
            ("cleaning", run_cleaning),
            ("transformation", run_transformation),
            ("splitting", run_splitting),
            ("enrichment", run_enrichment),
            ("selection", run_selection),
            ("training", run_training),
            ("robustness", run_robustness),
        ]
    )
    manifest: dict[str, object] = {
        "status": "running",
        "started": _timestamp(),
        "stages": [],
    }
    write_manifest(manifest)

    completed_stages: list[str] = []
    graph_number = 0
    for stage_name, run_stage in stage_list:
        print(f"Running {stage_name} stage...")
        try:
            run_stage()
            graph_number = save_figures(graph_number)
        except Exception as error:
            manifest.update(
                {
                    "status": "failed",
                    "failed_stage": stage_name,
                    "error": str(error),
                    "stages": completed_stages,
                }
            )
            write_manifest(manifest)
            raise
        completed_stages.append(stage_name)

    manifest.update(
        {
            "status": "success",
            "finished": _timestamp(),
            "stages": completed_stages,
            "graphs": sorted(path.name for path in BUILD.glob("graph_*.png")),
            "plot_directory": str(cfg.PLOTS.relative_to(cfg.ROOT)),
            "processed_outputs": sorted(
                path.name for path in cfg.DATA_PROCESSED.iterdir()
            ),
            "model_outputs": sorted(path.name for path in cfg.MODELS.iterdir()),
        }
    )
    write_manifest(manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
