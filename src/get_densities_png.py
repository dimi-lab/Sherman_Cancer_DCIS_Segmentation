import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from scipy.ndimage import maximum_filter
import imageio.v3 as iio  

from PIL import Image
Image.MAX_IMAGE_PIXELS = None

def dilate_positive_regions(binary_mask, window_size=64):
    footprint = np.ones((window_size, window_size), dtype=bool)
    dilated_mask = maximum_filter(binary_mask.astype(bool), footprint=footprint)
    return dilated_mask.astype(np.uint8)

# --- Settings ---
probability_map_dir = '../results/probability_maps/'  # PNGs directory
output_dir = '../results/'
output_csv = os.path.join(output_dir, 'density_scores.csv')
probability_thresholds = [.3, .4, .5]
window_sizes = [64, 128, 256, 512]

# --- Load existing results ---
if os.path.exists(output_csv):
    existing_df = pd.read_csv(output_csv)
    processed_set = set(zip(existing_df.uid, existing_df.threshold, existing_df.window_size))
    write_header = False
else:
    processed_set = set()
    write_header = True

# --- Prepare ---
probability_map_list = os.listdir(probability_map_dir)
uid_list = list(set([i.split('_')[0] for i in probability_map_list if i.endswith('.png')]))

# --- Main Loop ---
for uid in tqdm(uid_list):
    uid_prob_map_list = [i for i in probability_map_list if uid in i and i.endswith('.png')]

    if len(uid_prob_map_list) != 2:
        print(f'Unable to process {uid} - expected 2 probability maps, found {len(uid_prob_map_list)}')
        continue

    try:
        level_0_map = iio.imread(f'{probability_map_dir}/{uid}_cancer_0.png') / 255.0
        level_1_map = iio.imread(f'{probability_map_dir}/{uid}_cancer_1.png') / 255.0
    except Exception as e:
        print(f"Error reading {uid}: {e}")
        continue

    final_map = level_0_map * 0.7 + level_1_map * 0.3

    for threshold in probability_thresholds:
        binary_mask = (final_map > threshold).astype(np.uint8)

        for window_size in window_sizes:
            key = (uid, threshold, window_size)
            if key in processed_set:
                continue

            dilated = dilate_positive_regions(binary_mask, window_size=window_size)
            density_score = 0.0 if dilated.sum() == 0 else binary_mask.sum() / dilated.sum()

            row_df = pd.DataFrame([{
                "uid": uid,
                "threshold": threshold,
                "window_size": window_size,
                "density_score": density_score
            }])
            row_df.to_csv(output_csv, mode='a', header=write_header, index=False)
            write_header = False
            processed_set.add(key)

print("All results processed and saved.")
