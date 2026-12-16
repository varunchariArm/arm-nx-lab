# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from ng_model_gym.core.config.config_model import ConfigModel
ROOT = Path(__file__).resolve().parents[1]

def params():
    config = json.loads((ROOT / ".cache/src/neural-graphics-model-gym/src/ng_model_gym/usecases/nss/configs/nss_v1_template.json").read_text())
    config["model"].update(processing_backend="torch", gt_history_augmentation=False)
    config["dataset"]["path"] = {key: str(ROOT / "artifacts/nss-reference/dataset")
                                  for key in ["train", "validation", "test"]}
    return ConfigModel.model_validate(config)
