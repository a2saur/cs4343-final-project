'''
[For Alexa to do]
Overall data preprocessing
Loads data and runs processing functions
'''
import os
import pandas as pd
from saving_loading_helpers import *
from image_filters import blur_image, noise_image
from image_processing import resize_images, slice_image
from json_data_processing import get_formatted_row

# ---Settings---
IMG_PATH = 'sample_data/images/'
ANNO_PATH = 'sample_data/annotations/'
IMG_FOLDERS = []

OUTPUT_IMG_PATH = 'sample_data/cleaned_images/'
OUTPUT_ANNO_PATH = 'sample_data/cleaned_data.csv'

MAX_OBJECTS = 10
SLICE_WIDTH = 850
SLICE_HEIGHT = 500

# ---Setup---
newData = {
    "img_name":[],
}
jpgFiles = [pos_jpg for pos_jpg in os.listdir(IMG_PATH) if pos_jpg.endswith('.jpg')]
for obj in range(1, MAX_OBJECTS+1):
    for vals in ["exists", "label", "ambiguous", "out-of-frame", "xmin", "xmax", "ymin", "ymax"]:
        newData["object"+str(obj)+"_"+vals] = []
df = pd.DataFrame(newData)

# ---Loop through images---
for jpgFile in jpgFiles:
    # Load
    img_key = os.path.splitext(jpgFile)[0]
    img = load_image(IMG_PATH+IMG_FOLDERS+"/"+jpgFile)
    data = load_data(ANNO_PATH+img_key+".json")
    
    # resize image
    img, scale = resize_images(img)
    
    # add filters to images
    blurredImg = blur_image(img)
    noisyImg = noise_image(img)

    # slice images
    xMin = 0
    yMin = 0
    i = 1
    while xMin+SLICE_WIDTH < img.width:
        newImg = slice_image(img, xMin, yMin, SLICE_WIDTH, SLICE_HEIGHT)
        save_image(newImg, OUTPUT_IMG_PATH+img_key+"_U"+str(i))

        newBlurredImg = slice_image(blurredImg, xMin, yMin, SLICE_WIDTH, SLICE_HEIGHT)
        save_image(newBlurredImg, OUTPUT_IMG_PATH+img_key+"_B"+str(i))
        
        newNoisyImg = slice_image(noisyImg, xMin, yMin, SLICE_WIDTH, SLICE_HEIGHT)
        save_image(newNoisyImg, OUTPUT_IMG_PATH+img_key+"_N"+str(i))

        # format data
        imgInfo = get_formatted_row(data, scale, xMin, xMin+SLICE_WIDTH, yMin, yMin+SLICE_HEIGHT, minW=15, minH=15, maxObjects=MAX_OBJECTS)
        
        imgInfo["img_name"] = img_key+"_U"+str(i)
        df = pd.concat([df, pd.DataFrame([imgInfo])], ignore_index=True)
        imgInfo["img_name"] = img_key+"_B"+str(i)
        df = pd.concat([df, pd.DataFrame([imgInfo])], ignore_index=True)
        imgInfo["img_name"] = img_key+"_N"+str(i)
        df = pd.concat([df, pd.DataFrame([imgInfo])], ignore_index=True)

        i += 1