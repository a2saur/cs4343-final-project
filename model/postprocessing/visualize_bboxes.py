import json
import os
from PIL import Image, ImageDraw, ImageColor, ImageFont

LABELS = ["complementary", "regulatory", "warning", "other", "information"]

# Modified from Mapillary's example
def visualize_bboxes(image_key, bboxes, color='green', alpha=125, font=None):
    try:
        font = ImageFont.truetype('arial.ttf', 15)
    except:
        print('Falling back to default font...')
        font = ImageFont.load_default()

    with Image.open(os.path.join('../../data/cleaned-data/images', '{:s}.jpg'.format(image_key))) as img:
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