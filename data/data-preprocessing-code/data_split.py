'''
Assign processed images to training, validation,
and testing datasets.
'''

import os
import pandas as pd
import re

# --- File paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(BASE_DIR)

RAW_DATA_PATH = os.path.join(DATA_DIR, "raw-data")

CSV_PATH = os.path.join(
    DATA_DIR,
    "cleaned-data",
    "annotations",
    "cleaned_data.csv"
)

OUTPUT_PATH = os.path.join(
    DATA_DIR,
    "cleaned-data",
    "annotations",
    "cleaned_data_split.csv"
)

# --- Original dataset folders ---
IMG_FOLDERS = {
    "images_train0": "train",
    "images_train1": "train",
    "images_train2": "train",
    "images_val": "val",
    "images_test": "test"
}

# --- Check if cleaned data exists ---
if not os.path.isfile(CSV_PATH):
    raise FileNotFoundError(
        f"Cleaned CSV not found: {CSV_PATH}"
    )

# --- Map original images to dataset splits ---
image_splits = {}

for folder, split in IMG_FOLDERS.items():

    folder_path = os.path.join(RAW_DATA_PATH, folder)

    if not os.path.isdir(folder_path):
        raise FileNotFoundError(
            f"Image folder not found: {folder_path}"
        )

    for filename in os.listdir(folder_path):

        if filename.lower().endswith(".jpg"):

            img_key = os.path.splitext(filename)[0]

            # Check for overlapping dataset splits
            if img_key in image_splits:
                if image_splits[img_key] != split:
                    raise ValueError(
                        f"Image appears in multiple splits: {img_key}"
                    )

            image_splits[img_key] = split

# --- Load processed annotations ---
df = pd.read_csv(CSV_PATH)

# --- Identify original image ---
def get_original_key(img_name):

    # Remove processed image suffix:
    # _U1 = original
    # _B1 = blurred
    # _N1 = noisy

    img_name = os.path.splitext(img_name)[0]

    return re.sub(r"_[UBN]\d+$", "", img_name)

# --- Assign dataset splits ---
df["original_img"] = df["img_name"].apply(
    get_original_key
)

df["split"] = df["original_img"].map(
    image_splits
)

# --- Check for unmatched images ---
unmatched = df["split"].isna().sum()

if unmatched > 0:
    print("Unmatched images:", unmatched)

    print(
        df.loc[df["split"].isna(), "img_name"].head()
    )

    raise ValueError(
        "Some processed images could not be assigned a split."
    )

# --- Check for data leakage ---
split_check = df.groupby("original_img")["split"].nunique()

if (split_check > 1).any():
    raise ValueError("Data leakage detected!")

# --- Separate datasets ---
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]
test_df = df[df["split"] == "test"]

# --- Check dataset sizes ---
if train_df.empty or val_df.empty or test_df.empty:
    raise ValueError("One or more dataset splits are empty.")

# --- Save updated annotations ---
df.to_csv(OUTPUT_PATH, index=False)

# --- Display results ---
print("\n--- Dataset Split Summary ---")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))
print("Total images:", len(df))

print("\nDataset percentages:")
print(
    (df["split"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nData leakage check passed.")
print("Dataset splitting completed successfully.")

print("\nUpdated CSV saved to:")
print(OUTPUT_PATH)
