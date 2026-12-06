import os
import pandas as pd
from datasets import load_dataset, Image

os.environ["HF_TOKEN"] = "CENSORED"

print("Downloading dataset structure from Hugging Face...")

dataset = load_dataset("wargoninnovation/clothingdatasetsecondhand", split="train")

image_columns_to_drop = ['image', 'back_image', 'label_image', 'damageimage', 'damage2image', 'damage3image']
existing_image_cols = [col for col in image_columns_to_drop if col in dataset.column_names]

for col in existing_image_cols:
    dataset = dataset.cast_column(col, Image(decode=False))

print("Mapping number codes back to their original text strings...")

features = dataset.features

df = dataset.to_pandas()

if existing_image_cols:
    df = df.drop(columns=existing_image_cols)

for column_name in df.columns:

    if hasattr(features[column_name], 'int2str'):
        try:
            df[column_name] = df[column_name].apply(lambda x: features[column_name].int2str(int(x)) if pd.notna(x) else x)
        except Exception:
            pass 

output_filename = "wargon_thrift_original_text.csv"
print(f"Saving final text-only dataset to your computer...")
df.to_csv(output_filename, index=False)

print(f"\nSUCCESS! Open your CSV file now. It contains {df.shape[0]} rows of pure text categories!")