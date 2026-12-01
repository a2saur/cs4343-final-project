import copy
import torch
import torch.nn as nn

def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Train for one epoch and aggregate metrics over all examples.

    Args:
        model: Classification model producing raw logits of shape (B, K).
        loader: Nonempty iterable of (images, labels) minibatches.
        criterion: Mean-reduced classification loss, normally nn.CrossEntropyLoss().
        optimizer: Optimizer used to clear gradients and update model parameters.
        device: Device on which to run the model and minibatches.

    Returns:
        Tuple (average_loss, accuracy), weighted by example count across the
        entire loader. Accuracy is a fraction in [0, 1].

    Notes:
        Set training mode and update parameters in place.
    """
    model.train()
    
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        logits = model(images)
        loss = criterion(logits, labels)
        
        loss.backward()
        
        optimizer.step()
        
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size
    return total_loss/total_examples, total_correct/total_examples

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate classification loss and accuracy without gradient updates.

    Args:
        model: Classification model producing raw logits of shape (B, K).
        loader: Nonempty iterable of (images, labels) minibatches.
        criterion: Mean-reduced classification loss, normally nn.CrossEntropyLoss().
        device: Device on which to run the model and minibatches.

    Returns:
        Tuple (average_loss, accuracy), weighted by example count across the
        entire loader. Accuracy is a fraction in [0, 1].

    Notes:
        Set evaluation mode so BatchNorm uses saved running statistics.
    """
    model.eval()
    
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        logits = model(images)
        loss = criterion(logits, labels)
        
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size
        
    return total_loss/total_examples, total_correct/total_examples

def fit_model(
    model,
    train_loader,
    val_loader,
    lr=0.1,
    weight_decay=5e-4,
    epochs=50,
    device=DEVICE,
    verbose=True,
):
    """
    Train with Nesterov SGD and restore the best validation-accuracy checkpoint.

    Args:
        model: CNN to move to device and train in place.
        train_loader: Training minibatches with augmentation and shuffling.
        val_loader: Validation minibatches used for checkpoint selection.
        lr: Initial learning rate alpha; defaults to 0.1.
        weight_decay: SGD L2 penalty coefficient; defaults to 5e-4.
        epochs: Training epochs and CosineAnnealingLR T_max; defaults to 50.
        device: Execution device; defaults to DEVICE.
        verbose: Whether to print epoch metrics; defaults to True.

    Returns:
        History dictionary with train_loss, val_loss, train_acc, val_acc, and
        lr lists. Accuracies are fractions; lr is recorded before each scheduler
        step. The supplied model is restored to its best validation checkpoint.

    Notes:
        Use cross-entropy, SGD momentum=0.9 with nesterov=True and weight_decay,
        and a cosine learning-rate schedule. Do not use test data for selection.
    """
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    optimizer = torch.optim.SGD(
        model.parameters(), momentum=0.9,
        nesterov=True, lr=lr, weight_decay=weight_decay
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [], "lr": []
    }
    best_val_acc = -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    
    
    for epoch in range(1, epochs+1):
    
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
    
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
    
        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))
        history["lr"].append(float(current_lr))
    
        scheduler.step()
    
    model.load_state_dict(best_state)
    
    return history