from postprocessing.bboxes import iou

def greedy_nms(model_output, IOU_threshold=0.5):
    # model output will be size 13*8*(5+5+5) x 1

    # get all bboxes and sort by confidence (idx 4)
    bboxes = []
    for i in range(0, model_output.shape(0), 15):
        cellInfo = model_output[i:i+15]
        # bbox will be stored as [xmin, xmax, ymin, ymax, confidence, label]
        bbox1 = [cellInfo[0], cellInfo[1], cellInfo[2], cellInfo[3], cellInfo[4]]
        bbox1 += cellInfo[10:]

        bbox2 = [cellInfo[5], cellInfo[6], cellInfo[7], cellInfo[8], cellInfo[9]]
        bbox2 += cellInfo[10:]

        bboxes.append(bbox1)
        bboxes.append(bbox2)
    bboxes = sorted(bboxes, key=lambda bbox: bbox[4], reverse=True)

    # suppress overlapping boxes
    selectedBBoxes = []
    for bbox in bboxes:
        if len(selectedBBoxes) == 0:
            selectedBBoxes.append(bbox)
        else:
            bboxGood = True
            for bbox2 in selectedBBoxes:
                if iou(bbox, bbox2) > IOU_threshold:
                    bboxGood = False
                    break
            if bboxGood:
                selectedBBoxes.append(bbox)
    return selectedBBoxes