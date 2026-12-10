import copy
import random
import time

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from data_loading.data_loaders import make_loaders
from model import CustomCNN, initialize_weights
from model_training import fit_model, evaluate
from plotting_helpers import plot_history
from data_loading.data_loaders import collate_fn


# --- SETUP ---
SEED = 42
FINAL_EPOCHS = 20
BATCH_SIZE = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Device:", DEVICE)



# --- DATA LOADERS ---
train_loader, val_loader, test_loader = make_loaders(
    root="../data/cleaned-data",
    batch_size=BATCH_SIZE,
    num_workers=0,
    seed=SEED,
)

print("Training samples:", len(train_loader.dataset))
print("Validation samples:", len(val_loader.dataset))
print("Test samples:", len(test_loader.dataset))

# X_batch, y_batch = next(iter(train_loader))
img_batch, bboxes_batch, labels_batch = next(iter(train_loader))
print("Images:", img_batch.shape)
print("Number of images:", len(bboxes_batch))

for i in range(min(3, len(bboxes_batch))):
    print(f"Image {i}:")
    print("  Bounding boxes:", bboxes_batch[i].shape)
    print("Number of labels:", len(labels_batch[i]))



# --- TRAINING ---
# Create smaller loaders for hyperparameter tuning.
# TUNE_TRAIN_SIZE = min(10000, len(train_loader.dataset))
# TUNE_VAL_SIZE = min(2000, len(val_loader.dataset))

# _tune_train_dataset = Subset(train_loader.dataset, range(TUNE_TRAIN_SIZE))
# _tune_val_dataset = Subset(val_loader.dataset, range(TUNE_VAL_SIZE))

# candidate_configs = [
#     {"lr": 0.03, "weight_decay": 5e-4},
#     {"lr": 0.05, "weight_decay": 5e-4},
#     {"lr": 0.10, "weight_decay": 5e-4},
#     {"lr": 0.10, "weight_decay": 1e-4},
# ]

# search_results = []

# for config in candidate_configs:
#     lr = config["lr"]
#     wd = config["weight_decay"]
#     tune_train_loader = DataLoader(
#         _tune_train_dataset, batch_size=128, shuffle=True, num_workers=0, collate_fn=collate_fn
#     )
#     tune_val_loader = DataLoader(
#         _tune_val_dataset, batch_size=128, shuffle=False, num_workers=0, collate_fn=collate_fn
#     )
#     model = CustomCNN()
#     print("Parameters:", sum(p.numel() for p in model.parameters()))
#     print("Trainable parameters:", sum(
#         p.numel() for p in model.parameters() if p.requires_grad
#     ))
#     model.apply(initialize_weights)
#     startTime = time.time()
#     history = fit_model(
#         model, tune_train_loader, tune_val_loader,
#         lr=lr, weight_decay=wd, epochs=4,
#         device=DEVICE
#     )
#     endTime = time.time()
#     print("Time taken:", endTime-startTime)
#     search_results.append({
#         "lr": lr,
#         "weight_decay": wd,
#         # "val_acc": history["val_acc"][-1],
#         "val_loss": history["val_loss"][-1],
#     })
# # best_config = max(search_results, key=lambda r: r["val_acc"])
# best_config = min(search_results, key=lambda r: r["val_loss"])
# print("Best configuration:", best_config)



# --- FINAL TRAINING ---
final_model = CustomCNN()
print("Parameters:", sum(p.numel() for p in final_model.parameters()))
print("Trainable parameters:", sum(
    p.numel() for p in final_model.parameters() if p.requires_grad
))
final_model.apply(initialize_weights)

checkpoint = torch.load(
    "traffic_sign_checkpoint.pth",
    map_location=DEVICE,
    weights_only=True
)

final_model.load_state_dict(checkpoint["model_state_dict"])
final_model = final_model.to(DEVICE)

print("Resuming from epoch:", checkpoint["epoch"])
print("Previous validation loss:", checkpoint["val_loss"])

final_history = fit_model(
    final_model,
    train_loader,
    val_loader,
    lr = 0.00001,
    weight_decay = 0.0001,
    epochs=FINAL_EPOCHS,
    device=DEVICE,
)

# --- PLOTS ---
# plot_history(final_history)

# --- TEST SET EVALUATION ---
criterion = nn.CrossEntropyLoss()
test_loss, test_acc = evaluate(final_model, test_loader, criterion, DEVICE)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {100 * test_acc:.2f}%")
