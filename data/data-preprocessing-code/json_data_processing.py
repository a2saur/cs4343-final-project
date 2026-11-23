'''
[For Alexa to do]
Functions for processing json data
'''

def get_scaled_objects(objects, scale):
    newObjs = []
    for obj in objects:
        bbox = obj["bbox"]
        newObjs.append({
            "properties": obj["properties"],
            "bbox":{
                "xmin": bbox["xmin"]*scale,
                "ymin": bbox["ymin"]*scale,
                "xmax": bbox["xmax"]*scale,
                "ymax": bbox["ymax"]*scale,
            },
            "key": obj["key"],
            "label": obj["label"]
        })
    return newObjs

def get_cropped_objects(objects, xMin, xMax, yMin, yMax):
    newObjs = []
    for obj in objects:
        bbox = obj["bbox"]
        if bbox["xmin"] < xMin or bbox["xmax"] > xMax:
            pass
        elif bbox["ymin"] < yMin or bbox["ymax"] > yMax:
            pass
        else:
            newObjs.append(obj)
    return newObjs

def get_large_objects(objects, minW, minH):
    newObjs = []
    for obj in objects:
        bbox = obj["bbox"]
        if bbox["xmax"]-bbox["xmin"] < minW:
            pass
        elif bbox["ymax"]-bbox["ymin"] < minH:
            pass
        else:
            newObjs.append(obj)
    return newObjs

def sort_object_sizes(objects):
    return dict(sorted(objects, key=lambda obj: (obj["bbox"]["xmax"]-obj["bbox"]["xmin"])*(obj["bbox"]["ymax"]-obj["bbox"]["ymin"])), reverse=True)

def get_formatted_row(data, scale, xMin, xMax, yMin, yMax, minW=15, minH=15, maxObjects=7):
    objects = data["objects"]
    objects = get_scaled_objects(objects, scale)
    objects = get_cropped_objects(objects, xMin, xMax, yMin, yMax)
    objects = get_large_objects(objects, minW, minH)

    imgInfo = {}
    for i in range(1, maxObjects+1):
        objNum = "object"+str(i)
        if i >= len(objects):
            imgInfo[objNum+"_exists"] = 0
            for vals in ["label", "ambiguous", "out-of-frame", "xmin", "xmax", "ymin", "ymax"]:
                imgInfo[objNum+"_"+vals] = None
        else:
            imgInfo[objNum+"_exists"] = 1
            imgInfo[objNum+"_label"] = objects[i]["label"].split("-")[0]
            
            imgInfo[objNum+"_ambiguous"] = objects[i]["properties"]["ambiguous"]
            imgInfo[objNum+"_out-of-frame"] = objects[i]["properties"]["out-of-frame"]
            
            imgInfo[objNum+"_xmin"] = objects[i]["bbox"]["xmin"]
            imgInfo[objNum+"_xmax"] = objects[i]["bbox"]["xmax"]
            imgInfo[objNum+"_ymin"] = objects[i]["bbox"]["ymin"]
            imgInfo[objNum+"_ymax"] = objects[i]["bbox"]["ymax"]
    return imgInfo
