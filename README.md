### CS 4343 final project
**Team members:** Alexa Saur, Bao Tran Huynh, Conner Malone, Vu Nguyen
**Description:**

**Note:** data is downloaded from the [Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign)

### Structure Details:
 - **Model:** input is 850 x 500 pixels, model output is 13 x 8 x 15 which passes through NMS to output a list of bbox info in the form of **x min, x max, y min, y max, confidence, label1, label2, label3, label4, label5**
 - **Labels:** in order: complementary, regulatory, warning, other, information
 - **Data for model:** Images in a folder, data in a csv, both in `data/cleaned-data`
 - **Retrieving and processing data:** Data needs to be downloaded from Mapillary Traffic Sign Dataset and placed in raw-data, then run data_preprocessing.py to get the cleaned data (takes ~1 hr)

### Files & Organization:
**Note:** not all functions are listed, just the ones that may be called outside the script
- `data` - Contains data & data preprocessing scripts
    - `data/cleaned-data` - Data that has been run through data preprocessing scripts (*<u>not pushed to git</u>*), contains an `images` folder with images and `annotations` folder with csv data
    - `data/raw-data` - Data downloaded from Mapillary (*<u>not pushed to git</u>*), contains an `images` folder(s) with images and an `annotations` folder with json data
    - `data/data-preprocessing-code` - Scripts for formatting the data for model use
        - `data_preprocessing.py`: runs preprocessing
        - `image_filters.py`: contains a **blur_image** and **noise_image** functions to apply filters to an image
        - `image_processing`: contains **resize_image** and **slice_image** functions to take care of scaling and slicing an image
        - `json_data_processing`: contains **get_formatted_row** function to get appropriate bounding boxes in a csv format
        - `saving_loading_helpers`: contains **load_image**, **save_image**, and **load_data** to help handle loading and saving
        - `test_image_processing.py`: runs data preprocessing functions and saves to test-data
    - `data/test-data`: tests data preprocessing functions (effects, cropping, resize)
- `model` - Contains model setup and training scripts
    - `model/data_loading` - Scripts for loading data
        - `check_image_annos.py` - Checks if any labels are lacking an image
        - `data_loaders.py` - contains **make_loaders** function, which returns a train_loader, val_loader, and test_loader
        - `traffic_dataset.py` - contains **TrafficDataset** data loader class
        - `visualize_bboxes.py` - contains **visualize_bboxes** and **visualize_image** to overlay bounding boxes on an image
    - `model/postprocessing` - Scripts for processing the model's output
        - `bboxes.py`: contains **iou** function, which calculates the iou of two bounding boxes, and **corners_to_center_size** to convert coner bboxes to center & size bboxes
        - `live_demo_test.py`: currently just has functionality to get a screencapture. Was eventually going to be used to show live model output on a video.
        - `nms.py`: contains **greedy_nms** function, which performs greedy non-maximum suppression on the model's output
    - `evaluator.py`: evaluation module from Vu. Currently not used
    - `experiments.py`: experiments module from Vu. Currently not used
    - `model_layers.py`: contains **ConvBNReLU** and **SkipConnectionBlock** (skip connection not currently used) classes
    - `model_training.py`: contains **fit_model** functions for training the model
    - `model.py`: contains **CustomCNN** and **LargeCustomCNN** class and **initialize_weights** function for the model. LargeCustomCNN uses YOLOv1 sizes while CustomCNN has half the channels
    - `plotting_helpers.py`: contains **plot_history** function to visualize the model performance history, not currently used
    - `train_model.py`: runs training and evaluation on the model
