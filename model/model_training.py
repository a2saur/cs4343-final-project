import copy
import torch
import time
import torch.nn as nn
from postprocessing.nms import greedy_nms
from postprocessing.bboxes import iou, corners_to_center_size
import numpy as np

def get_object_for_cell(x, y, bboxes, labels):
    # 850 x 500 -> 13 x 8
    # bboxes in xmin, xmax, ymin, ymax
    minX = (850/13)*x
    maxX = (850/13)*(x+1)
    minY = (500/8)*y
    maxY = (500/8)*(y+1)
    for i in range(len(bboxes)):
        centeredBBox = corners_to_center_size(bboxes[i]) # formatted centerX, centerY, width, height
        if centeredBBox[0] >= minX and centeredBBox[0] <= maxX:
            if centeredBBox[1] >= minY and centeredBBox[1] <= maxY:
                return bboxes[i], labels[i]
    return None, None

def calc_losses(predictions, real_bboxes, real_labels, lambaCoords=5, lambdaNoObj=0.5):
    # Predictions: (13 x 8 x 15)
    #   xmin, xmax, ymin, ymax, confidence, 
    #   xmin, xmax, ymin, ymax, confidence, labels

    coordLoss = predictions.new_zeros(())
    confidenceLoss = predictions.new_zeros(())
    noObjConfidenceLoss = predictions.new_zeros(())
    classLoss = predictions.new_zeros(())
    for y in range(8):
        for x in range(13):
            cell_pred = predictions[y, x]
            bbox1 = cell_pred[0:5]
            bbox2 = cell_pred[5:10]
            classes = cell_pred[10:15]
            real_bbox, real_class_tensor = get_object_for_cell(x, y, real_bboxes, real_labels)

            if real_bbox is not None:
                # compare bbox and such
                iou1 = iou(bbox1[:4], real_bbox)
                iou2 = iou(bbox2[:4], real_bbox)

                if iou1.detach().item() >= iou2.detach().item():
                    responsible = bbox1
                    other = bbox2
                    best_iou = iou1
                else:
                    responsible = bbox2
                    other = bbox1
                    best_iou = iou2

                # Coordinate loss
                single_coordLoss = (responsible[0] - real_bbox[0])**2
                single_coordLoss += (responsible[1] - real_bbox[1])**2
                single_coordLoss += (responsible[2] - real_bbox[2])**2
                single_coordLoss += (responsible[3] - real_bbox[3])**2
                coordLoss += single_coordLoss

                # Confidence loss
                confidenceLoss += (responsible[4] - best_iou.detach()) ** 2

                # No-object confidence loss for the other box
                noObjConfidenceLoss += other[4] ** 2

                # Classification loss
                single_classLoss = ((classes - real_class_tensor) ** 2).sum()
                classLoss += single_classLoss
            else:
                # Both boxes are responsible for identifying that there are no objects
                noObjConfidenceLoss += bbox1[4] ** 2
                noObjConfidenceLoss += bbox2[4] ** 2

    total_loss = (
        lambaCoords * coordLoss
        + confidenceLoss
        + lambdaNoObj * noObjConfidenceLoss
        + classLoss
    )

    # print(
    #     "Coord:", coordLoss.item(),
    #     "Confidence:", confidenceLoss.item(),
    #     "NoObj:", noObjConfidenceLoss.item(),
    #     "Class:", classLoss.item()
    # )

    return total_loss

def train_one_epoch(model, loader, optimizer, device):
    """
    Train for one epoch and aggregate metrics over all examples.
    """
    model.train()
    
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for images, bboxes, labels in loader:
        images = images.to(device, non_blocking=True)
        bboxes = [bbox.to(device) for bbox in bboxes]
        labels = [
            torch.tensor(label, dtype=torch.float32, device=device)
            for label in labels
        ]
        
        optimizer.zero_grad()
        
        logits = model(images)

        if not torch.isfinite(logits).all():
            print("Model predictions contain NaN/Inf")
            print("Finite values:", torch.isfinite(logits).sum().item(),
                "/", logits.numel())
            print("Prediction range:",
                logits.nan_to_num().min().item(),
                logits.nan_to_num().max().item())
            raise RuntimeError("Non-finite model predictions")

        batch_losses = []
        for i in range(logits.shape[0]):
            loss = calc_losses(logits[i], bboxes[i], labels[i])

            if not torch.isfinite(loss):
                print("Non-finite loss on training batch")
                print("Image index:", i)
                print("Bounding boxes:", bboxes[i])
                print("Labels:", labels[i])
                raise RuntimeError("Non-finite training loss")

            batch_losses.append(loss)

        batch_loss = torch.stack(batch_losses).mean()

        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()
        
        batch_size = images.size(0)
        total_loss += batch_loss.item() * batch_size
        total_examples += batch_size
    return total_loss/total_examples

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_loss = 0.0
    total_examples = 0

    for images, bboxes, labels in loader:
        images = images.to(device, non_blocking=True)
        bboxes = [bbox.to(device) for bbox in bboxes]
        labels = [
            torch.tensor(label, dtype=torch.float32, device=device)
            for label in labels
        ]

        logits = model(images)

        batch_size = images.size(0)
        batch_losses = []

        for i in range(batch_size):
            loss = calc_losses(logits[i], bboxes[i], labels[i])
            batch_losses.append(loss)

        batch_loss = torch.stack(batch_losses).mean()

        total_loss += batch_loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples

def fit_model(
    model,
    train_loader,
    val_loader,
    lr=0.1,
    weight_decay=5e-4,
    epochs=50,
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    """
    Train with Nesterov SGD and restore the best validation-accuracy checkpoint.
    """
    model = model.to(device)
    
    optimizer = torch.optim.SGD(
        model.parameters(), momentum=0.9,
        nesterov=True, lr=lr, weight_decay=weight_decay
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {
        "train_loss": [], 
        "val_loss": [],
        "lr": []
    }
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    
    
    for epoch in range(1, epochs+1):
        startTime = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )
    
        val_loss = evaluate(model, val_loader, device)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                best_state,
                "best_model.pth"
            )
            print("New best model saved! New loss:", best_val_loss)
    
        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["lr"].append(float(current_lr))

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss
        }

        torch.save(
            checkpoint,
            "traffic_sign_checkpoint.pth"
        )
        print("Epoch", epoch, "checkpoint saved! Train loss:", train_loss, ", val loss:", val_loss)
        endTime = time.time()
        print("Time:", endTime-startTime)
        
        scheduler.step()
    
    model.load_state_dict(best_state)
    
    return history