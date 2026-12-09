import json
import os
from PIL import Image, ImageDraw, ImageColor, ImageFont
import pandas as pd

LABELS = ["complementary", "regulatory", "warning", "other", "information"]

# Modified from Mapillary's example
def visualize_bboxes(image_key, bboxes, color='green', alpha=125, font=None, img_folder='../../data/cleaned-data/images'):
    try:
        font = ImageFont.truetype('arial.ttf', 15)
    except:
        print('Falling back to default font...')
        font = ImageFont.load_default()

    with Image.open(os.path.join(img_folder, '{:s}.jpg'.format(image_key))) as img:
        img = img.convert('RGBA')
        img_draw = ImageDraw.Draw(img)

        rects = Image.new('RGBA', img.size)
        rects_draw = ImageDraw.Draw(rects)

        for bbox in bboxes:
            # bbox in format of [xmin, xmax, ymin, ymax, confidence, label1, label2, label3, label4, label5]
            x1 = bbox[0]
            x2 = bbox[1]
            y1 = bbox[2]
            y2 = bbox[3]
            confidence = bbox[4]
            labelChoices = bbox[5:]
            class_name = LABELS[labelChoices.index(max(labelChoices))]
            label = class_name+" ("+str(confidence)+")"

            color_tuple = ImageColor.getrgb(color)
            if len(color_tuple) == 3:
                color_tuple = color_tuple + (alpha,)
            else:
                color_tuple[-1] = alpha

            rects_draw.rectangle((x1+1, y1+1, x2-1, y2-1), fill=color_tuple)
            img_draw.line(((x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)), fill='black', width=1)
            
            img_draw.text((x1 + 5, y1 + 5), label, font=font)

        img = Image.alpha_composite(img, rects)

        return img

def one_hot_label(label):
    oneHotLbl = [0]*5
    oneHotLbl[LABELS.index(label)] = 1
    return oneHotLbl


def visualize_image(image_key, img_folder='../../data/cleaned-data/images', csv_path='../../data/cleaned-data/cleaned_data.csv'):
    df = pd.read_csv(csv_path)
    # img_name, objectX_exists, objectX_label, objectX_ambiguous, objectX_out-of-frame, 
    # objectX_xmin, objectX_xmax, objectX_ymin, objectX_ymax
    imgInfo = df.loc[df["img_name"] == image_key].to_dict('records')[0]
    bboxes = []

    for i in range(1, 8):
        if imgInfo["object"+str(i)+"_exists"]:
            bbox = [
                imgInfo["object"+str(i)+"_xmin"],
                imgInfo["object"+str(i)+"_xmax"],
                imgInfo["object"+str(i)+"_ymin"],
                imgInfo["object"+str(i)+"_ymax"],
                1]
            bbox += one_hot_label(imgInfo["object"+str(i)+"_label"])
            bboxes.append(bbox)
        else:
            break

    return visualize_bboxes(image_key, bboxes, img_folder=img_folder)

if __name__ == "__main__":
    IMG_KEY = "jnq7pZRo5ezsdSnHS-SfmQ_N2"
    visualize_image(IMG_KEY, "../../data/sample_data/cleaned_images", "../../data/sample_data/cleaned_data.csv").show()