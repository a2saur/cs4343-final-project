import pandas as pd
import os

DATA_PATH = "../../data/cleaned-data/"
jpgFiles = [pos_jpg for pos_jpg in os.listdir(DATA_PATH+"images/") if pos_jpg.endswith('.jpg')]
annos = pd.read_csv(DATA_PATH+"annotations/cleaned_data.csv")

for imgKey in list(annos["img_name"]):
    if imgKey+".jpg" not in jpgFiles:
        print(imgKey, "not found")