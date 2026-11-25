'''
[For Alexa to do]
Helper functions for saving and loading data for preprocessing
'''
from PIL import Image
import json

def load_image(path):
    return Image.open(path)

def save_image(img, path):
    img.save(path)


def load_data(path):
    with open(path, 'r') as file:
        data = json.load(file)
    return data

