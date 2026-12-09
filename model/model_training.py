import copy
import torch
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

    print(
        "Coord:", coordLoss.item(),
        "Confidence:", confidenceLoss.item(),
        "NoObj:", noObjConfidenceLoss.item(),
        "Class:", classLoss.item()
    )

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
        batch_losses = []
        for i in range(logits.shape[0]):
            loss = calc_losses(
                logits[i],
                bboxes[i],
                labels[i]
            )
            batch_losses.append(loss)

        batch_loss = torch.stack(batch_losses).mean()
        
        batch_loss.backward()
        
        optimizer.step()
        
        batch_size = images.size(0)
        total_loss += batch_loss.item() * batch_size
        # total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size
    return total_loss/total_examples#, total_correct/total_examples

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
# @torch.no_grad()
# def evaluate(model, loader, device):
    # """
    # Evaluate classification loss and accuracy without gradient updates.
    # """
    # model.eval()
    
    # total_loss = 0.0
    # total_correct = 0
    # total_examples = 0
    
    # for images, bboxes, labels in loader:
    #     images = images.to(device, non_blocking=True)
    #     bboxes = [bbox.to(device) for bbox in bboxes]
    #     labels = [
    #         torch.tensor(label, dtype=torch.float32, device=device)
    #         for label in labels
    #     ]
        
    #     logits = model(images)
    #     loss = calc_losses(logits, bboxes, labels)
    #     pred = greedy_nms(logits) # will return bboxes with coords, confidence, labels
        
    #     batch_size = labels.size(0)
    #     total_loss += loss.item() * batch_size
    #     total_correct += (logits.argmax(dim=1) == labels).sum().item()
    #     total_examples += batch_size
        
    # return total_loss/total_examples, total_correct/total_examples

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
        # "train_acc": [], 
        # "val_acc": [], 
        "lr": []
    }
    best_val_acc = -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    
    
    for epoch in range(1, epochs+1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )
        # train_loss, train_acc = train_one_epoch(
        #     model, train_loader, optimizer, device
        # )
    
        val_loss = evaluate(model, val_loader, device)
        # val_loss, val_acc = evaluate(model, val_loader, device)
    
        # if val_acc > best_val_acc:
        #     best_val_acc = val_acc
        #     best_state = copy.deepcopy(model.state_dict())
        if val_loss > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
    
        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        # history["train_acc"].append(float(train_acc))
        # history["val_acc"].append(float(val_acc))
        history["lr"].append(float(current_lr))
    
        scheduler.step()
    
    model.load_state_dict(best_state)
    
    return history