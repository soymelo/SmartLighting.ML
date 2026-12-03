"""Bases temporárias pequenas para testar o protocolo sem gerar os 730 dias."""

import json
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from smartlighting_ml.experiment import load_experiment
from smartlighting_ml.generate import write_dataset as generate_dataset
from smartlighting_ml.prepare import write_dataset as prepare_dataset


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def small_experiment():
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        root = Path(directory)
        config = json.loads((ROOT / "config/experiment_730_days.json").read_text(encoding="utf-8"))
        for relative_path in config["frozen_inputs_sha256"]:
            target = root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / relative_path).read_bytes())
        config["experiment_id"] = "test_small_protocol"
        config["generation"]["days"] = 4
        config["temporal_split"].update(initial_training_days=2, validation_days=1, final_test_days=1)
        config["selection"]["candidate_training_days"] = 2
        config["learning_curve"]["training_days"] = [1, 2]
        path = root / "config/experiment.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        experiment = load_experiment(path)
        processed = root / "processed"
        for scenario_id, scenario in experiment.scenarios.items():
            for seed in config["generation"]["seeds"]:
                generated = root / "generated" / scenario_id / f"seed_{seed}"
                output = processed / scenario_id / f"seed_{seed}"
                generate_dataset(scenario, date(2025, 1, 1), 4, seed, generated)
                prepare_dataset(scenario, generated, output)
        yield root, experiment, processed
