### CS 4343 final project
**Team members:** Alexa Saur, Bao Tran Huynh, Conner Malone, Vu Nguyen
**Description:**

**Note:** data is downloaded from the [Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign)

### File organization:
`data` - Contains data & data preprocessing scripts
 - `data/raw-data` - Data downloaded from Mapillary (*not pushed to git*)
 - `data/cleaned-data` - Data that has been run through data preprocessing scripts (*not pushed to git*)
 - `data/data-preprocessing-code` - Scripts for formatting the data for model use
`model` - Contains model setup and training scripts

### File & running details:
 - **Data for model:** Images in a folder, data in a csv, both in `data/cleaned-data`
 - **Model:** input is 850 x 500 pixels, model output is 13 x 8 x 15 which passes through NMS to output a list of bbox info in the form of x min, x max, y min, y max, confidence, label1, label2, label3, label4, label5
 - **Labels:** in order: complementary, regulatory, warning, other, information