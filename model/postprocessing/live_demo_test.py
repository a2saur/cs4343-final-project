# Source - https://stackoverflow.com/a/54246290
# Posted by mlz7, modified by community. See post 'Timeline' for change history
# Retrieved 2026-12-03, License - CC BY-SA 4.0

import numpy as np
import cv2
from mss import MSS
from PIL import Image

bounding_box = {'top': 100, 'left': 0, 'width': 850, 'height': 500}

sct = MSS()

while True:
    sct_img = sct.grab(bounding_box)
    cv2.imshow('screen', np.array(sct_img))

    if (cv2.waitKey(1) & 0xFF) == ord('q'):
        cv2.destroyAllWindows()
        break
