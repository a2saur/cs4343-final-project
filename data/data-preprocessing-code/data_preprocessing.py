'''
Overall data preprocessing
Loads data and runs processing functions
'''
import os
import pandas as pd
from saving_loading_helpers import *
from image_filters import blur_image, noise_image
from image_processing import resize_image, slice_image
from json_data_processing import get_formatted_row

# ---Settings---
IMG_PATH = '../sample_data/images/'
ANNO_PATH = '../sample_data/annotations/'
IMG_FOLDERS = ['']

OUTPUT_IMG_PATH = '../sample_data/cleaned_images/'
OUTPUT_ANNO_PATH = '../sample_data/cleaned_data.csv'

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
imgNum = 0
rows = []
for imgFolder in IMG_FOLDERS:
    print(imgFolder)
    for jpgFile in jpgFiles:
        if imgNum % 100 == 0:
            print(imgNum)
        imgNum += 1
        
        blurOn = imgNum % 3 == 0
        noiseOn = imgNum % 4 == 0

        # Load
        img_key = os.path.splitext(jpgFile)[0]
        img = load_image(IMG_PATH+imgFolder+"/"+jpgFile)
        data = load_data(ANNO_PATH+img_key+".json")
        
        # resize image
        img, scale = resize_image(img)
        
        # add filters to images
        if blurOn:
            blurredImg = blur_image(img)
        if noiseOn:
            noisyImg = noise_image(img)

        # slice images
        yMin = 0
        i = 1
        xSliceStarts = list(range(0, img.width - SLICE_WIDTH + 1, SLICE_WIDTH))
        if img.width % SLICE_WIDTH > 0:
            xSliceStarts.append(img.width - SLICE_WIDTH)
        for xMin in xSliceStarts:
            dYOpts = [0]
            if img.height > SLICE_HEIGHT:
                dYOpts.append(img.height - SLICE_HEIGHT)
            for dY in dYOpts:
                # format data
                imgInfo = get_formatted_row(data, scale, xMin, xMin+SLICE_WIDTH, yMin+dY, yMin+dY+SLICE_HEIGHT, minW=15, minH=15, maxObjects=MAX_OBJECTS)
                
                newImg = slice_image(img, xMin, yMin+dY, SLICE_WIDTH, SLICE_HEIGHT)
                save_image(newImg, OUTPUT_IMG_PATH+img_key+"_U"+str(i)+".jpg")
                imgInfo["img_name"] = img_key+"_U"+str(i)
                rows.append(imgInfo.copy())

                if blurOn:
                    newBlurredImg = slice_image(blurredImg, xMin, yMin+dY, SLICE_WIDTH, SLICE_HEIGHT)
                    save_image(newBlurredImg, OUTPUT_IMG_PATH+img_key+"_B"+str(i)+".jpg")
                    imgInfo["img_name"] = img_key+"_B"+str(i)
                    rows.append(imgInfo.copy())

                if noiseOn:
                    newNoisyImg = slice_image(noisyImg, xMin, yMin+dY, SLICE_WIDTH, SLICE_HEIGHT)
                    save_image(newNoisyImg, OUTPUT_IMG_PATH+img_key+"_N"+str(i)+".jpg")
                    imgInfo["img_name"] = img_key+"_N"+str(i)
                    rows.append(imgInfo.copy())
                
                i += 1

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_ANNO_PATH)