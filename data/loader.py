from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from configs.schema import DataConfig


def get_transforms():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])


def load_cifar10(data_dir: str, batch_size: int, num_workers: int, download: bool = True):
    transform = get_transforms()

    train_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=download, transform=transform
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=download, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, test_loader


def create_dataloader(config: DataConfig):
    if config.dataset_name == "CIFAR10":
        return load_cifar10(
            data_dir=config.data_dir,
            batch_size=config.batch_size,
            num_workers=config.num_workers
        )
    else:
        raise ValueError(f"Unsupported dataset: {config.dataset_name}")