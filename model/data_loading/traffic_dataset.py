import torch
from PIL import Image
import pandas as pd
import numpy as np
import os
from data_loading.visualize_bboxes import one_hot_label

class TrafficDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, annotation_file, max_objects=7):
        self.image_dir = image_dir
        self.annotations = pd.read_csv(annotation_file)
        self.image_names = self.annotations["img_name"].tolist()
        self.max_objects = max_objects

    def __len__(self):
        # number of images
        return len(self.image_names)

    def __getitem__(self, idx):
        # load image and corresponding bboxes
        imgInfo = self.annotations.iloc[idx]
        img_name = self.image_names[idx]
        image_path = os.path.join(self.image_dir, img_name + ".jpg")

        with Image.open(image_path) as image:
            img = np.array(image.convert("RGB"), dtype=np.float32)
        img = img / 255.0 # Normalize pixel values to the interval [0, 1]
        img = np.transpose(img, (2, 0, 1))
        
        bboxes = []
        labels = []
        for i in range(1, self.max_objects+1):
            if imgInfo["object"+str(i)+"_exists"]:
                bboxes.append([
                    imgInfo["object"+str(i)+"_xmin"],
                    imgInfo["object"+str(i)+"_xmax"],
                    imgInfo["object"+str(i)+"_ymin"],
                    imgInfo["object"+str(i)+"_ymax"]
                ])
                labels.append(one_hot_label(imgInfo["object"+str(i)+"_label"]))

        img = torch.from_numpy(img)
        bboxes = torch.tensor(bboxes, dtype=torch.float32).reshape(-1, 4)

        return img, bboxes, labels