from image_processing import resize_image, slice_image
from saving_loading_helpers import save_image, load_image, load_data
from image_filters import blur_image, noise_image

FOLDER = "../test-data/"
IMAGE_KEY = "Bh36Ed4HBJatMpSNnFTgTw"

img = load_image(FOLDER+IMAGE_KEY+".jpg")

resizeImg, scale = resize_image(img)
save_image(resizeImg, FOLDER+IMAGE_KEY+"_resize.jpg")

blurImg = blur_image(resizeImg)
save_image(blurImg, FOLDER+IMAGE_KEY+"_blur.jpg")

noiseImg = noise_image(resizeImg)
save_image(noiseImg, FOLDER+IMAGE_KEY+"_noise.jpg")

sliceImg = slice_image(resizeImg, 0, 0, 850, 500)
save_image(sliceImg, FOLDER+IMAGE_KEY+"_slice.jpg")