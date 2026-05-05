# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PyTorch CNN project with CIFAR-10 dataset support. Uses `uv` for environment management.

## Commands

```bash
# Run training with default config
uv run python main.py

# Run with custom config
uv run python scripts/train.py --config configs/default.yaml

# Validate imports work
uv run python -c "from models.cnn import CNN; from configs.schema import load_config; print('OK')"
```

## Architecture

### Config System (configs/)
- `schema.py` defines Pydantic models (`DataConfig`, `ModelConfig`, `TrainConfig`, `Config`)
- `default.yaml` stores hyperparameter values
- `load_config()` returns a `Config` instance with validation and YAML serialization

### Model System (models/)
- `blocks.py` contains reusable components: `ConvBlock`, `ConvBlockWithPool`
- `cnn.py` defines `CNN` class using blocks; input_channels and num_classes are configurable
- Extensible: add new models to this directory and export in `__init__.py`

### Data Loading (data/)
- `loader.py` provides `create_dataloader(config)` factory function
- Currently supports CIFAR-10 only; add new loaders for other datasets

### Training Utilities (utils/)
- `train.py`: `train_epoch()`, `validate()`, `save_checkpoint()`
- `evaluate.py`: `evaluate()` for inference metrics
- `logger.py`: `setup_logger()` returns configured logging instance

### Entry Point (scripts/train.py)
- Orchestrates: config loading → data → model → optimizer → training loop
- Saves checkpoints every 5 epochs to `config.train.save_dir`

## Adding New Models

1. Create `models/my_model.py` with a class inheriting from `nn.Module`
2. Update `models/__init__.py` to export the new model
3. Optionally add model-specific config fields to `ModelConfig` in `configs/schema.py`