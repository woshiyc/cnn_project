import torch
import torch.nn as nn
import torch.optim as optim
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.schema import load_config
from data.loader import create_dataloader
from models.cnn import CNN
from utils.train import train_epoch, validate, save_checkpoint
from utils.logger import setup_logger


def main(config_path: str = None):
    config = load_config(config_path)

    logger = setup_logger()
    logger.info(f"Config: {config.model_dump()}")

    device = torch.device(config.train.device if config.train.device != "auto" else
                         "cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_loader, test_loader = create_dataloader(config.data)

    model = CNN(
        input_channels=config.model.input_channels,
        num_classes=config.model.num_classes
    ).to(device)
    logger.info(f"Model:\n{model}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.train.learning_rate, weight_decay=config.train.weight_decay)

    for epoch in range(1, config.train.epochs + 1):
        logger.info(f"Epoch {epoch}/{config.train.epochs}")

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, config.train.log_interval
        )
        val_loss, val_acc = validate(model, test_loader, criterion, device)

        logger.info(f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%")
        logger.info(f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%")

        if epoch % 5 == 0:
            save_checkpoint(
                model, optimizer, epoch,
                f"{config.train.save_dir}/checkpoint_epoch_{epoch}.pt"
            )

    save_checkpoint(model, optimizer, config.train.epochs, f"{config.train.save_dir}/final_model.pt")
    logger.info("Training completed!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Path to config yaml file")
    args = parser.parse_args()
    main(args.config)