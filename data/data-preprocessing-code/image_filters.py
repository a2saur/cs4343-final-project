'''
Functions for applying filters to images
'''
from PIL import ImageFilter, Image
import numpy as np

def blur_image(img):
    return img.filter(ImageFilter.BLUR)


# Based on https://stackoverflow.com/a/59991417
def noise_image(img, amount=0.1):
    newImg = np.copy(np.array(img))

    for x in [0, 1]:
        spacing = np.ceil(amount*newImg.size*0.5)
        coords = [np.random.randint(0, i-1, int(spacing)) for i in newImg.shape]
        newImg[tuple(coords)] = x
    return Image.fromarray(newImg)