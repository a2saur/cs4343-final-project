import os
from data_loading.traffic_dataset import TrafficDataset
from torch.utils.data import random_split
from torch.utils.data import DataLoader
import torch

def collate_fn(batch):
    images, bboxes, labels = zip(*batch)
    images = torch.stack(images)
    return images, bboxes, labels

def make_loaders(
    root="../../data/cleaned-data",
    batch_size=128,
    num_workers=0,
    seed=42,
):
    image_path = os.path.join(root, "images")
    anno_path = os.path.join(root, "annotations/cleaned_data.csv")
    dataset = TrafficDataset(
        image_dir=image_path,
        annotation_file=anno_path
    )

    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    print("Train, val, test sizes:", train_size, val_size, test_size)

    generator = torch.Generator().manual_seed(seed)

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_loader, val_loader, test_loader = make_loaders()
    images, bboxes, labels = next(iter(train_loader))

    print(images.shape)
    print(len(bboxes))
    print(len(labels))

    for i in range(3):
        print(f"Image {i}:")
        print("Bounding boxes:", bboxes[i].shape)
        print("Labels:", labels[i])