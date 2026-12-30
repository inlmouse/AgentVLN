# AgentVLN — Agent Guide

## Project Overview

AgentVLN is the official code release for the ECCV 2026 paper "AgentVLN: Towards Agentic Vision-and-Language Navigation". It is an embodied navigation framework for long-horizon vision-and-language navigation (VLN) in unseen environments. The framework formulates VLN as a POSMDP and follows a **VLM-as-Brain** paradigm: a fine-tuned Qwen3-VL vision-language model performs high-level semantic reasoning, while low-level perception and planning are delegated to a plug-and-play skill library (top-down mapping, exploration-target generation, action execution).

The repository contains four concerns:

1. **Simulation code** (`agentvln/`): training, evaluation, and Habitat-Lab integration for R2R-CE / RxR-CE benchmarks.
2. **Dataset generation tooling** (`dataset_tool/`): an expert-driven exploration pipeline that runs inside Habitat to produce the AgentVLN-Instruct training data.
3. **Real-robot skill library** (`skill_library/third_party/`): vendored ROS 2 packages used for deployment on Unitree G1 humanoid and Go2 quadruped robots.
4. **Hardware & assets** (`hardware/`, `assets/`): 3D-printable camera mounts (STL) and paper figures/videos.

## Repository Layout

```
agentvln/                        Main Python package (simulation)
├── configs/
│   └── habitat_eval_config.yaml Default config for habitat evaluation
├── train/
│   ├── train_vln.py             Training entry point (fine-tunes Qwen3-VL)
│   ├── train_config.py          VLNTrainConfig dataclass (auto-exposed as CLI args)
│   └── trainer.py               VLNTrainer (HF Trainer subclass, per-module param groups)
├── datasets/
│   ├── vln_nav_dataset.py       Reads exploration_data.json (schema v3) + LMDB image stores
│   ├── llava_video_dataset.py   Optional LLaVA-Video co-training data
│   ├── nav_dataset_config.py    NavDatasetConfig dataclass
│   └── vln_nav_collator.py      VLNDataCollator (tokenization, label masking)
├── eval/
│   ├── eval_habitat.py          Evaluation entry point (Habitat rollout loop, prompt
│   │                            building, model-response parsing, visualization)
│   ├── navigation_metrics.py    SR / SPL / NDTW metrics, RxR ground-truth handling
│   ├── visualization.py         Top-down map / RGB overlay rendering
│   └── habitat_utils/           Map building, floor management, exploration-target
│                                generation, coordinate transforms, actuation noise
└── habitat_extensions/          Custom Habitat-Lab measures and map utilities

dataset_tool/                    Dataset generation pipeline
├── run_exploration.py           Entry point: generates training episodes in Habitat
├── json_converter.py            Entry point: compact JSON <-> human-readable JSON
└── agentvln_dataset_pipeline/
    ├── config/                  YAML configs + habitat task config (vln_r2r.yaml)
    ├── integrations/habitat/    Habitat environment creation and measures
    ├── mapping/                 Top-down maps, floor manager, trajectory mapper,
    │                            exploration targets (numba-accelerated)
    ├── navigation/              Expert follower and action executor
    ├── storage/                 DatasetWriter + LMDB image store
    ├── application/             Runner and EpisodeGenerator
    ├── core/                    Data models and dataset contract
    └── tools/                   json_converter implementation, LMDB audit tool

skill_library/third_party/       Vendored ROS 2 packages (C++, CMake, do not modify lightly)
├── FAST_LIO_ROS2/               LiDAR-inertial odometry for real robots
└── livox_camera_calib_ROS2/     LiDAR-camera extrinsic calibration

hardware/3D_Printed/             STL files (D455 camera mounts for G1/Go2, G1 sole)
assets/                          Paper images, videos, supplementary PDF
```

## Technology Stack

- **Language**: Python 3 (all first-party code), C++ (vendored ROS 2 packages).
- **ML**: PyTorch, HuggingFace Transformers (`AutoModelForImageTextToText`), Qwen3-VL as the base VLM, optional DeepSpeed (`--deepspeed`), `flash_attention_2` attention. External logging is disabled (`report_to="none"` by default).
- **Simulation**: Habitat-Lab / Habitat-Sim (`habitat`, `magnum`) with the Matterport3D scene dataset; VLN-CE task configs (R2R and RxR).
- **Vision/data**: OpenCV (`cv2`), NumPy, numba (`njit` for exploration-target generation), LMDB for image storage, PyYAML configs, networkx.
- **Robotics deployment**: ROS 2 (the third-party packages build with colcon/catkin via their own `CMakeLists.txt` / `package.xml`).

**There is no packaging metadata** — no `pyproject.toml`, `setup.py`, `requirements.txt`, or lockfile. The repo is not an installable library; entry-point scripts insert the repo root into `sys.path` themselves, so **run everything from the repository root**. The README lists "Add installation and environment setup instructions" as an open TODO, so dependencies must be inferred from imports (see list above).

## Build and Run Commands

There is no build step for the Python code. The ROS 2 packages under `skill_library/third_party/` are built independently with standard ROS 2 tooling (colcon/catkin + cmake) in a ROS 2 workspace; they are not part of the Python workflow.

### 1. Generate training data (in Habitat)

```bash
python dataset_tool/run_exploration.py \
    --config dataset_tool/agentvln_dataset_pipeline/config/exploration_config.yaml \
    [--debug] [--debug-episodes N]
```

Produces `exploration_data.json` plus LMDB image stores under `output.base_path`. This is the data format the trainer consumes. `dataset_tool/json_converter.py` converts between compact and human-readable JSON; `dataset_tool/agentvln_dataset_pipeline/tools/audit.py` audits LMDB stores.

### 2. Train (fine-tune Qwen3-VL)

```bash
python agentvln/train/train_vln.py \
    --model_name_or_path Qwen/Qwen3-VL-2B \
    --vln_data_roots /path/to/generated/dataset_root ... \
    --output_dir ./output [--deepspeed ds_config.json]
```

Every field of `VLNTrainConfig` (`agentvln/train/train_config.py`) is automatically exposed as a CLI argument — add new options to the dataclass, not to argparse. Each dataset root must contain an `exploration_data.json` (schema version 3). The trainer freezes the vision encoder by default and uses separate learning rates for LLM / projector / vision encoder. Checkpoint auto-resume: if `output_dir` contains a checkpoint, training resumes from it unless `--resume_from_checkpoint false`.

### 3. Evaluate (in Habitat)

```bash
python agentvln/eval/eval_habitat.py \
    --config agentvln/configs/habitat_eval_config.yaml \
    [--debug] [--debug-episodes N] [--no-vis] [--plan-interval K]
```

The YAML config selects dataset (`R2R` or `RxR`), checkpoint path, evaluation hyperparameters (plan interval, max steps, success distance), and stop rules. Results are written under `output.base_path` (default `./eval_results`).

## Development Conventions

- **Config-driven design**: runtime behavior lives in YAML files (`agentvln/configs/habitat_eval_config.yaml`, `dataset_tool/.../exploration_config.yaml`, `vln_r2r.yaml`). **These configs ship with hardcoded placeholder/local absolute paths** (`/path/to/...`, `/home/...`, `/nvidialab/...`) that must be edited per machine — do not treat them as working defaults.
- **Dataclass configs**: training options are declared as dataclasses and auto-converted to CLI flags (`train_vln.py:parse_args`). Follow this pattern for new options.
- **Entry-point scripts self-bootstrap `sys.path`**; intra-repo imports are absolute from the repo root (e.g. `from agentvln.datasets... import ...`).
- **Action space convention**: `0=STOP, 1=FORWARD, 2=TURN_LEFT, 3=TURN_RIGHT` (15° turns, 0.25 m steps). Model outputs use text prefixes `<frontiers_coord>`, `<target>`, `<action>`; see `ResponseParser` in `eval_habitat.py`.
- **Dataset schema**: generated datasets carry a `schema_version` field; the trainer requires **schema v3** (`VLNNavDataset._validate_schema`). Images are stored in LMDB, addressed by keys in the JSON metadata.
- Comments and documentation are in English. Keep them sparse — no docstring-only changes without need.
- Not a git repository snapshot concern: there is no CI, no pre-commit, no formatter config in the repo. Match the existing style (plain `logging` module, `argparse` CLIs, type hints used inconsistently).

## Testing Instructions

There is **no test suite** — no `tests/` directory, no pytest/unittest configuration, no CI. Validation is done by:

- `--debug` / `--debug-episodes N` flags on both `run_exploration.py` and `eval_habitat.py` to run a few episodes end-to-end.
- `debug.visualization: true` / `--no-vis` on the evaluator to inspect rendered RGB + top-down map frames per step.
- `dataset_tool/agentvln_dataset_pipeline/tools/audit.py` to verify generated LMDB datasets.

Any behavior change should be smoke-tested with a debug run against a real Habitat + MP3D installation before being considered done; full evaluation requires the R2R/RxR VLN-CE datasets and GPU.

## Deployment Process

- **Simulation**: no deployment; training/eval run directly on a GPU workstation with Habitat-Sim.
- **Real robots** (Unitree G1 humanoid, Go2 quadruped): the fine-tuned model runs locally on-device (edge inference). The vendored ROS 2 packages provide odometry (`FAST_LIO_ROS2`) and LiDAR-camera calibration (`livox_camera_calib_ROS2`); camera hardware mounts are the STLs in `hardware/3D_Printed/`. The ROS-side agent integration code itself is not in this repo — only the third-party dependencies are vendored.

## Security Considerations

- `train_vln.py` sets `HF_ALLOW_VULNERABLE_TORCH_LOAD=1` and monkey-patches out transformers' `check_torch_load_is_safe`, and models load with `trust_remote_code=True`. Only load checkpoints and model repos you trust — remote code execution is possible by design here.
- YAML configs contain absolute local paths; do not commit machine-specific paths or credentials.
- LMDB/image data and checkpoints can be large; output directories (`./output`, `./eval_results`) are not managed — clean up deliberately.
- The vendored code under `skill_library/third_party/` retains upstream licenses (see their `LICENSE` files); preserve attribution if modified.
