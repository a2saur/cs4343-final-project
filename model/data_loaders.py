import copy
import random

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

# ------------------------------
# CODE FROM CS 4343 HOMEWORK 2
# To be changed: the function
# make_loaders will be called
# ------------------------------


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

def build_transforms():
    """Build CIFAR-10 augmentation and evaluation pipelines.

    Returns:
        Tuple (train_transform, eval_transform) of composed transforms.
        Training uses crop, flip, tensor conversion, and normalization; evaluation
        uses only tensor conversion and normalization with CIFAR10_MEAN/STD.
    """
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    ])
    return train_transform, eval_transform

def make_loaders(
    root="./data",
    batch_size=128,
    val_size=5000,
    num_workers=0,
    seed=42,
):
    """Create disjoint CIFAR-10 training/validation loaders and an official test loader.

    Args:
        root: Directory for cached or downloaded CIFAR-10 data; defaults to ./data.
        batch_size: Minibatch size for all three loaders; defaults to 128.
        val_size: Number of training-set images reserved for validation; defaults to 5000.
        num_workers: DataLoader worker-process count; defaults to 0.
        seed: Random seed controlling the train/validation split; defaults to 42.

    Returns:
        Tuple (train_loader, val_loader, test_loader). Batches contain images
        of shape (B, 3, 32, 32) and integer labels of shape (B,). Only training
        uses random augmentation and shuffling.

    Notes:
        The 45,000/5,000 split in the Markdown assumes val_size=5000.
        The official test set remains separate from the split.
    """
    train_transform, eval_transform = build_transforms()
    train_aug = datasets.CIFAR10(
        root=root, train=True, download=True, transform=train_transform
    )
    train_eval = datasets.CIFAR10(
        root=root, train=True, download=True, transform=eval_transform
    )
    test_dataset = datasets.CIFAR10(
        root=root, train=False, download=True, transform=eval_transform
    )
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_aug), generator=generator).tolist()
    
    train_size = len(train_aug) - val_size
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    if train_size + val_size > len(train_aug):
        raise ValueError("train_size + val_size exceeds the SVHN training set")
    
    train_dataset = Subset(train_aug, train_indices)
    val_dataset = Subset(train_eval, val_indices)
    
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    return train_loader, val_loader, test_loader