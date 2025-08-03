import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from scipy.ndimage import maximum_filter
import imageio.v3 as iio  

from PIL import Image
Image.MAX_IMAGE_PIXELS = None

import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point, box
from shapely.geometry.polygon import Polygon as ShapelyPolygon
from matplotlib.patches import Polygon as MplPolygon
from scipy.ndimage import center_of_mass
from skimage.draw import disk

local = False

cps2_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Data/mayo_ml_brca_cps2.csv'
cps3_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Data/mayo_ml_brca_cps3.csv'

if local:
    cps2_dir = cps2_dir.replace('/tmp/m271367/sherman_radisky/','T:/')
    cps3_dir = cps3_dir.replace('/tmp/m271367/sherman_radisky/','T:/')

cps2 = pd.read_csv(cps2_dir)
cps3 = pd.read_csv(cps3_dir)
cps2['study'] = 'cps2'
cps3['study'] = 'cps3'

all_cps = pd.concat([cps2,cps3])
all_cps = all_cps.drop_duplicates('CURRENT_LABEL').reset_index(drop=True)

all_cps.study.value_counts()

def density_in_circle_at_com(binary_image, r, plot=True):
    """
    Computes density of positive pixels within a circular region
    centered at the center of mass, and plots the clipped circular boundary.

    Parameters:
        binary_image (2D array): Binary mask (bool or 0/1).
        r (int): Radius of the circular region in pixels.
        plot (bool): Whether to show the plot.

    Returns:
        float: Density of positive pixels in the circular region.
    """
    h, w = binary_image.shape

    # Compute center of mass
    com = center_of_mass(binary_image)
    com_row, com_col = float(com[0]), float(com[1])

    # Create binary circular mask
    mask = np.zeros_like(binary_image, dtype=bool)
    rr, cc = disk((int(round(com_row)), int(round(com_col))), radius=r, shape=binary_image.shape)
    mask[rr, cc] = True

    # Compute intersection and density
    intersection = binary_image & mask
    num_inside = np.count_nonzero(intersection)
    total_circle_area = np.count_nonzero(mask)
    density = num_inside / total_circle_area if total_circle_area > 0 else 0.0

    if plot:
        fig, ax = plt.subplots()
        ax.imshow(binary_image, cmap='gray')
        ax.set_title(f"Circular Mask Clipped to Image — Density = {density:.3f}")
        ax.plot(com_col, com_row, 'rx')

        # Build circle and clip it to image boundary
        circle = Point(com_col, com_row).buffer(r)
        image_box = box(0, 0, w, h)
        clipped_circle = circle.intersection(image_box)

        if isinstance(clipped_circle, ShapelyPolygon):
            coords = np.array(clipped_circle.exterior.coords)
            patch = MplPolygon(coords, edgecolor='red', facecolor='none', linewidth=2)
            ax.add_patch(patch)

        ax.axis('off')
        plt.show()

    return density

# --- Settings ---
probability_map_dir = '../results/probability_maps/'  # PNGs directory
output_dir = '../results/'
output_csv = os.path.join(output_dir, 'radius_density_scores.csv')
probability_thresholds = [.3, .4, .5]

# --- Load existing results ---
if os.path.exists(output_csv):
    existing_df = pd.read_csv(output_csv)
    processed_set = set(zip(existing_df.uid, existing_df.threshold))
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

        radius = all_cps.loc[all_cps['CURRENT_LABEL']==uid,'size1']*1000/4
        if all(radius.isna()):
            radius = all_cps.loc[all_cps['CURRENT_LABEL']==uid,'tumor_size']*1000/4 

        radius = radius.values[0]

        key = (uid, threshold)
        if key in processed_set:
            continue

        density_score = density_in_circle_at_com(
            binary_mask>threshold,
            r=radius,
        )

        row_df = pd.DataFrame([{
            "uid": uid,
            "threshold": threshold,
            "density_score": density_score
        }])
        row_df.to_csv(output_csv, mode='a', header=write_header, index=False)
        write_header = False
        processed_set.add(key)

print("All results processed and saved.")
