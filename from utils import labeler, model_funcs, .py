from utils import labeler, model_funcs, plotting
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump
from joblib import load
import numpy as np
import rasterio
import os
import matplotlib.pyplot as plt

labels_df = labeler.labeling_session(
    image_folder="data/LandSat/GSL"
    n_samples=30,
    crop_size=100,
    patch_size=5,
    out_csv="data/LandSat/GSL/training_samples.csv"
)

#1 is true, 0 is false

# Load your labeled data
df = pd.read_csv("data/LandSat/GSL/training_samples.csv")

# Features (must match what you created earlier)
FEATURES = ["blue", "green", "red", "ndwi", "brightness"]

X = df[FEATURES].values
y = df["label"].values.astype(int)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

dump(model, "data/LandSat/GSL/water_rf_model.joblib")

y_pred = model.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

model = load("data/LandSat/GSL/water_rf_model.joblib")
inpath = "data/LandSat/GSL"
outpath = "prediction/LandSat/GSL"
date = "2025_07"

input_filepath = f"{inpath}/GSL_{date}.tif"
output_filepath = f"{outpath}/GSL_{date}.tif"

#make the filepath directory if it doesn't exist
os.makedirs(outpath, exist_ok=True)

mask = model_funcs.classify_image(
    tif_path=input_filepath,
    model=model,
    out_path=output_filepath
)

area = model_funcs.water_area_km2(mask, pixel_size_m=150)
print(f"Lake area: {area:.2f} km²")


plotting.plot_image_overlay_mask(input_filepath, mask, date=date)

#Apply model to all images in the folder
for filename in os.listdir(inpath):
    if filename.endswith(".tif"):
        date = filename.split("_")[1].split(".")[0]
        input_filepath = os.path.join(inpath, filename)
        output_filepath = os.path.join(outpath, f"GSL_{date}.tif")
        
        mask = model_funcs.classify_image(
            tif_path=input_filepath,
            model=model,
            out_path=output_filepath
        )
        
        area = model_funcs.water_area_km2(mask, pixel_size_m=150)
        print(f"{date}: Lake area: {area:.2f} km²")

        #Create a time series plot of lake area over time
dates = []
areas = []
for filename in os.listdir(outpath):
    if filename.endswith(".tif"):
        date = filename.split("_")[1].split(".")[0]
        output_filepath = os.path.join(outpath, filename)
        
        with rasterio.open(output_filepath) as src:
            mask = src.read(1)
        
        area = model_funcs.water_area_km2(mask, pixel_size_m=150)
        dates.append(date)
        areas.append(area)  
# Sort by date
dates, areas = zip(*sorted(zip(dates, areas)))
plt.figure(figsize=(10, 6))
plt.plot(dates, areas, marker='o')
plt.title("Lake Area Over Time")
plt.xlabel("Date")
plt.ylabel("Area (km²)")
plt.xticks(rotation=45)
plt.grid()
plt.tight_layout()
plt.show()