### CS 4343 final project
**Team members:** Alexa Saur, Bao Tran Huynh, Conner Malone, Vu Nguyen
**Description:**

**Note:** data is downloaded from the [Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign)

### Structure Details:
 - **Data for model:** Images in a folder, data in a csv, both in `data/cleaned-data`
 - **Model:** input is 850 x 500 pixels, model output is 13 x 8 x 15 which passes through NMS to output a list of bbox info in the form of **x min, x max, y min, y max, confidence, label1, label2, label3, label4, label5**
 - **Labels:** in order: complementary, regulatory, warning, other, information

### Files & Organization:
- `data` - Contains data & data preprocessing scripts
    - `data/raw-data` - Data downloaded from Mapillary (*<u>not pushed to git</u>*), contains an `images` folder(s) with images and an `annotations` folder with json data
    - `data/cleaned-data` - Data that has been run through data preprocessing scripts (*<u>not pushed to git</u>*), contains an `images` folder with images and `annotations` folder with csv data
    - `data/data-preprocessing-code` - Scripts for formatting the data for model use
        - `data_preprocessing.py`: runs preprocessing
        - `image_filters.py`: contains a **blur_image** and **noise_image** functions to apply filters to an image
        - `image_processing`: contains **resize_images** and **slice_image** functions to take care of scaling and slicing an image
        - `json_data_processing`: contains **get_formatted_row** function to get appropriate bounding boxes in a csv format
        - `saving_loading_helpers`: contains **load_image**, **save_image**, and **load_data** to help handle loading and saving
- `model` - Contains model setup and training scripts
    - `model/postprocessing` - Scripts for processing the model's output
        - `bboxes.py`: contains **iou** function, which calculates the iou of two bounding boxes
        - `nms.py`: contains **greedy_nms** function, which performs greedy non-maximum suppression on the model's output
        - `visualize_bboxes.py`: contains **visualize_bboxes** function, which overlays identified bounding boxes and their labels on an image
    - `data_loaders.py`: contains **make_loaders** function to be called for training the model
    - `model_layers.py`: contains **ConvBNReLU** and **SkipConnectionBlock** (not currently used) classes
    - `model_training.py`: contains **fit_model** and **evaluate** functions for training and evaluating the model
    - `model.py`: contains **CustomCNN** class and **initialize_weights** function for the model
    - `plotting_helpers.py`: contains **plot_history** function to visualize the model performance history
    - `train_model.py`: runs training and evaluation on the model