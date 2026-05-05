from pydantic import BaseModel, Field
from typing import Optional
import yaml
from pathlib import Path


class DataConfig(BaseModel):
    dataset_name: str = Field(default="CIFAR10", description="Dataset name")
    data_dir: str = Field(default="./data", description="Data directory")
    batch_size: int = Field(default=64, description="Batch size")
    num_workers: int = Field(default=2, description="Number of data loading workers")


class ModelConfig(BaseModel):
    model_name: str = Field(default="CNN", description="Model architecture")
    input_channels: int = Field(default=3, description="Number of input channels")
    num_classes: int = Field(default=10, description="Number of output classes")


class TrainConfig(BaseModel):
    epochs: int = Field(default=10, description="Number of training epochs")
    learning_rate: float = Field(default=0.001, description="Learning rate")
    weight_decay: float = Field(default=0.0, description="Weight decay")
    device: str = Field(default="auto", description="Device (auto/cuda/cpu)")
    save_dir: str = Field(default="./checkpoints", description="Checkpoint save directory")
    log_interval: int = Field(default=100, description="Logging interval (steps)")


class Config(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        return cls(**raw)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.model_dump(), f, default_flow_style=False)


def load_config(config_path: Optional[str] = None) -> Config:
    if config_path and Path(config_path).exists():
        return Config.from_yaml(config_path)
    return Config()