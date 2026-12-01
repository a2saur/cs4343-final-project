def iou(bbox1, bbox2):
    """
    Takes in two bounding boxes and calculates the intersection over union

    Args:
        bbox1: an array of [xmin, xmax, ymin, ymax] for the first bounding box
        bbox2: an array of [xmin, xmax, ymin, ymax] for the second bounding box

    Returns:
        Int, calculated intersection over union
    """
    minXInter = max(bbox1[0], bbox2[0])
    minYInter = max(bbox1[2], bbox2[2])
    maxXInter = min(bbox1[1], bbox2[1])
    maxYInter = min(bbox1[3], bbox2[3])

    intersectArea = max(0, (maxXInter-minXInter)) * max(0, (maxYInter-minYInter))
    bbox1Area = (bbox1[1]-bbox1[0]) * (bbox1[3]-bbox1[2])
    bbox2Area = (bbox2[1]-bbox2[0]) * (bbox2[3]-bbox2[2])
    unionArea = bbox1Area + bbox2Area - intersectArea

    if unionArea == 0:
        return 0
    else:
        return intersectArea/unionArea