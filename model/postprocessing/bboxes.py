import torch

def iou(bbox1, bbox2):
    """
    Bounding boxes formatted as [xmin, xmax, ymin, ymax].
    """

    minXInter = torch.maximum(bbox1[0], bbox2[0])
    minYInter = torch.maximum(bbox1[2], bbox2[2])
    maxXInter = torch.minimum(bbox1[1], bbox2[1])
    maxYInter = torch.minimum(bbox1[3], bbox2[3])

    intersectWidth = torch.clamp(maxXInter - minXInter, min=0)
    intersectHeight = torch.clamp(maxYInter - minYInter, min=0)

    intersectArea = intersectWidth * intersectHeight

    bbox1Area = (
        torch.clamp(bbox1[1] - bbox1[0], min=0) *
        torch.clamp(bbox1[3] - bbox1[2], min=0)
    )

    bbox2Area = (
        torch.clamp(bbox2[1] - bbox2[0], min=0) *
        torch.clamp(bbox2[3] - bbox2[2], min=0)
    )

    unionArea = bbox1Area + bbox2Area - intersectArea

    return intersectArea / torch.clamp(unionArea, min=1e-8)

def corners_to_center_size(bbox):
    """
    Takes in a bbox with [xmin, xmax, ymin, ymax] and returns [centerX, centerY, width, height]
    """
    midX = (bbox[0] + bbox[1])/2
    midY = (bbox[2] + bbox[3])/2
    width = bbox[1] - bbox[0]
    height = bbox[3] - bbox[2]
    return [midX, midY, width, height]