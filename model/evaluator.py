"""Object-detection evaluation utilities for the CS 4343 traffic-sign project.

Decoded prediction format:
    [xmin, xmax, ymin, ymax, confidence, class0_score, ..., class4_score]

Ground-truth objects may contain ``bbox`` and ``label`` keys, or flat
xmin/xmax/ymin/ymax/label keys. Labels may be one of LABELS or class IDs 0-4.

IMPORTANT: This module evaluates DECODED detections. The model's raw
13x8x15 output must be decoded according to the model's actual output
parameterization before calling evaluate_detections().
"""

from collections import defaultdict
import math

LABELS = ["complementary", "regulatory", "warning", "other", "information"]


def _as_float(value):
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _label_id(label):
    if isinstance(label, str):
        if label not in LABELS:
            raise ValueError(f"Unknown class label {label!r}; expected one of {LABELS}")
        return LABELS.index(label)
    if hasattr(label, "tolist"):
        label = label.tolist()
    if isinstance(label, (list, tuple)):
        if len(label) != len(LABELS):
            raise ValueError("A one-hot/class-score label must contain five values")
        return max(range(len(label)), key=lambda i: label[i])
    result = int(label)
    if not 0 <= result < len(LABELS):
        raise ValueError(f"Class id must be in [0, 4], got {result}")
    return result


def _bbox_from_object(obj):
    if "bbox" in obj:
        box = obj["bbox"]
        if isinstance(box, dict):
            return [box[k] for k in ("xmin", "xmax", "ymin", "ymax")]
        return list(box)
    return [obj[k] for k in ("xmin", "xmax", "ymin", "ymax")]


def _normalize_detection(det):
    """Return (box, confidence, class_id) from a decoded detection."""
    if isinstance(det, dict):
        box = _bbox_from_object(det)
        confidence = det.get("confidence", det.get("score", 1.0))
        if "class_scores" in det:
            class_id = _label_id(det["class_scores"])
        else:
            class_id = _label_id(det.get("label", det.get("class_id")))
    else:
        values = det.tolist() if hasattr(det, "tolist") else list(det)
        if len(values) < 6:
            raise ValueError("A detection needs box(4), confidence, and class information")
        box, confidence = values[:4], values[4]
        class_id = _label_id(values[5:10]) if len(values) >= 10 else _label_id(values[5])
    box = [_as_float(v) for v in box]
    if len(box) != 4:
        raise ValueError("Bounding boxes must be [xmin, xmax, ymin, ymax]")
    return box, _as_float(confidence), class_id


def _normalize_ground_truth(obj):
    box = [_as_float(v) for v in _bbox_from_object(obj)]
    label = obj.get("label", obj.get("class_id"))
    return box, _label_id(label)


def intersection_over_union(box_a, box_b):
    """Calculate IoU for boxes in [xmin, xmax, ymin, ymax] format."""
    ax1, ax2, ay1, ay2 = map(float, box_a)
    bx1, bx2, by1, by2 = map(float, box_b)
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _average_precision(recall, precision):
    """Compute interpolated AP using the precision envelope."""
    mrec = [0.0] + list(recall) + [1.0]
    mpre = [0.0] + list(precision) + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]
               for i in range(len(mrec) - 1))


def evaluate_detections(predictions, ground_truths, iou_threshold=0.5,
                        confidence_threshold=0.0):
    """Evaluate decoded detections and return aggregate and per-class metrics."""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have the same number of images")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")

    gt_by_class = {c: {} for c in range(len(LABELS))}
    n_gt = [0] * len(LABELS)
    pred_by_class = {c: [] for c in range(len(LABELS))}

    for image_id, objects in enumerate(ground_truths):
        for obj in objects:
            box, cls = _normalize_ground_truth(obj)
            gt_by_class[cls].setdefault(image_id, []).append(box)
            n_gt[cls] += 1

    for image_id, detections in enumerate(predictions):
        for det in detections:
            box, confidence, cls = _normalize_detection(det)
            if confidence >= confidence_threshold:
                pred_by_class[cls].append((confidence, image_id, box))

    per_class = {}
    total_tp = total_fp = total_fn = 0
    aps = []
    for cls, class_name in enumerate(LABELS):
        detections = sorted(pred_by_class[cls], key=lambda x: x[0], reverse=True)
        matched = {image_id: set() for image_id in gt_by_class[cls]}
        tp_flags, fp_flags = [], []
        tp = fp = 0
        for _score, image_id, pred_box in detections:
            candidates = gt_by_class[cls].get(image_id, [])
            best_iou, best_idx = 0.0, -1
            for idx, gt_box in enumerate(candidates):
                if idx in matched.get(image_id, set()):
                    continue
                overlap = intersection_over_union(pred_box, gt_box)
                if overlap > best_iou:
                    best_iou, best_idx = overlap, idx
            if best_idx >= 0 and best_iou >= iou_threshold:
                matched[image_id].add(best_idx)
                tp += 1
                tp_flags.append(1)
                fp_flags.append(0)
            else:
                fp += 1
                tp_flags.append(0)
                fp_flags.append(1)

        fn = n_gt[cls] - tp
        total_tp += tp
        total_fp += fp
        total_fn += fn
        if n_gt[cls] > 0:
            cumulative_tp = cumulative_fp = 0
            recalls, precisions = [], []
            for t, f in zip(tp_flags, fp_flags):
                cumulative_tp += t
                cumulative_fp += f
                recalls.append(cumulative_tp / n_gt[cls])
                precisions.append(cumulative_tp / max(cumulative_tp + cumulative_fp, 1))
            ap = _average_precision(recalls, precisions) if detections else 0.0
            aps.append(ap)
            class_precision = tp / max(tp + fp, 1)
            class_recall = tp / n_gt[cls]
            per_class[class_name] = {
                "precision": class_precision,
                "recall": class_recall,
                "f1": 2 * class_precision * class_recall / max(class_precision + class_recall, 1e-12),
                "ap": ap, "tp": tp, "fp": fp, "fn": fn, "ground_truth": n_gt[cls],
            }
        else:
            per_class[class_name] = {
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "ap": None, "tp": tp, "fp": fp, "fn": fn, "ground_truth": 0,
            }

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    accuracy = total_tp / max(total_tp + total_fp + total_fn, 1)

    map_value = sum(aps) / len(aps) if aps else 0.0
    return {
        "iou_threshold": float(iou_threshold),
        "confidence_threshold": float(confidence_threshold),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map": map_value,
        "map50": map_value,  # Same value because this call uses one IoU threshold.
        "tp": total_tp, "fp": total_fp, "fn": total_fn,
        "per_class": per_class,
        "num_images": len(ground_truths),
    }


def evaluate_multiple_iou_thresholds(predictions, ground_truths,
                                     thresholds=(0.5, 0.75),
                                     confidence_threshold=0.0):
    """Return separate evaluation results for each requested IoU threshold.

    This is a collection of per-threshold results, not COCO mAP@[.5:.95].
    """
    results = {}
    for threshold in thresholds:
        key = float(threshold)
        results[key] = evaluate_detections(
            predictions, ground_truths,
            iou_threshold=key,
            confidence_threshold=confidence_threshold,
        )
    return results


def ground_truths_from_csv_row(row, max_objects=7):
    """Convert one pandas Series/dict row from cleaned_data.csv to GT objects."""
    objects = []
    for index in range(1, max_objects + 1):
        exists = row.get(f"object{index}_exists", 0)
        if exists is None or (isinstance(exists, float) and math.isnan(exists)) or not bool(exists):
            continue
        label = row.get(f"object{index}_label")
        coords = [row.get(f"object{index}_{key}") for key in ("xmin", "xmax", "ymin", "ymax")]
        if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in coords):
            continue
        objects.append({"bbox": coords, "label": label})
    return objects


def evaluate_model_outputs(predictions_by_image, ground_truths_by_image,
                           iou_threshold=0.5, confidence_threshold=0.0):
    """Named wrapper for evaluating lists of decoded model outputs."""
    return evaluate_detections(
        predictions_by_image, ground_truths_by_image,
        iou_threshold=iou_threshold,
        confidence_threshold=confidence_threshold,
    )


def calculate_loss(raw_predictions, targets, loss_fn):
    """Calculate the model's training loss and return it as a Python float."""
    import torch

    loss = loss_fn(raw_predictions, targets)
    if isinstance(loss, dict):
        loss = sum(loss.values())
    elif isinstance(loss, (tuple, list)):
        loss = sum(loss)
    if not torch.is_tensor(loss):
        loss = torch.tensor(float(loss))
    return loss.detach().item()


def _move_to_device(value, device):
    """Move tensors nested in common target containers to a device."""
    import torch

    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


def evaluate_validation_loss(model, dataloader, loss_fn, device):
    """Calculate sample-weighted average validation loss without gradients.

    Supports tensor targets and nested dict/list/tuple target structures.
    The dataloader must yield (images, targets).
    """
    import torch

    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = _move_to_device(targets, device)
            raw_predictions = model(images)
            loss = calculate_loss(raw_predictions, targets, loss_fn)
            batch_size = images.size(0)
            total_loss += loss * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot calculate validation loss: dataloader produced no samples")
    return total_loss / total_samples


def calculate_confusion_matrix(predictions, ground_truths, iou_threshold=0.5,
                               confidence_threshold=0.0):
    """Build a 5x5 class confusion matrix from IoU-matched detections.

    Rows are ground-truth classes and columns are predicted classes. Unmatched
    predictions and missed ground-truth objects are not represented in this
    matrix; use evaluate_detections() for FP/FN accounting.
    """
    import numpy as np

    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have the same number of images")
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)

    for image_id, (image_predictions, image_truths) in enumerate(zip(predictions, ground_truths)):
        truths = [_normalize_ground_truth(obj) for obj in image_truths]
        detections = []
        for det in image_predictions:
            box, confidence, cls = _normalize_detection(det)
            if confidence >= confidence_threshold:
                detections.append((box, cls, confidence))
        detections.sort(key=lambda item: item[2], reverse=True)
        used_truths = set()
        for pred_box, pred_cls, _confidence in detections:
            best_iou, best_index = 0.0, None
            for index, (gt_box, _gt_cls) in enumerate(truths):
                if index in used_truths:
                    continue
                overlap = intersection_over_union(pred_box, gt_box)
                if overlap > best_iou:
                    best_iou, best_index = overlap, index
            if best_index is not None and best_iou >= iou_threshold:
                gt_cls = truths[best_index][1]
                matrix[gt_cls, pred_cls] += 1
                used_truths.add(best_index)
    return matrix
