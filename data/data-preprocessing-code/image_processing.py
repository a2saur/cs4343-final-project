'''
Functions for processing images
'''
# Resize to 850 x 500
def resize_images(img, targetSize=500):
    width, height = img.shape[:2]
    scale = targetSize/height
    resized_img = img.resize((int(width*scale), int(height*scale)))
    return resized_img, scale

def slice_image(img, xMin, yMin, width, height):
    return img.crop((xMin, yMin, xMin+width, yMin+height))