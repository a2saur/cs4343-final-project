'''
Functions for processing images
'''
# Resize to 850 x 500
def resize_image(img):
    width, height = img.size
    scale = max((850/width), (500/height))
    resized_img = img.resize((int(width*scale), int(height*scale)))
    
    return resized_img, scale

def slice_image(img, xMin, yMin, width, height):
    return img.crop((xMin, yMin, xMin+width, yMin+height))