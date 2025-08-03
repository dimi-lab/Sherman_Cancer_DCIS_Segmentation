import os
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

# Allow large images
Image.MAX_IMAGE_PIXELS = None

# Input paths
CSV_PATH = '../results/density_scores.csv'
PROB_MAP_DIR = '../results/probability_maps'
OUTPUT_CSV = '../results/threshold_areas.csv'

# Read input CSV
results_df = pd.read_csv(CSV_PATH)
prob_thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

# Write header once
header_written = False

for im_name in tqdm(results_df['uid'].unique(), desc="Processing images"):
    # Load and normalize image
    im_path = os.path.join(PROB_MAP_DIR, f"{im_name}_cancer_0.png")
    im = np.array(Image.open(im_path)) / 255.0
    
    # Compute results for current image
    result = {'uid': im_name, 'image_size': int(im.size)}
    result.update({f'threshold_{t}': int(np.count_nonzero(im > t)) for t in prob_thresholds})
    
    # Convert to DataFrame (1-row)
    row_df = pd.DataFrame([result])
    
    # Append to CSV
    row_df.to_csv(OUTPUT_CSV, mode='a', header=not header_written, index=False)
    header_written = True  # Only write header for first row
