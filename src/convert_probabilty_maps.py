import os
import numpy as np

from tqdm import tqdm

import matplotlib.pyplot as plt
from PIL import Image

import numpy as np
import cv2  # or use PIL if you prefer

def prob_map_to_8bit(prob_map):
    """
    Convert a probability map (float32, 0-1) to 8-bit grayscale image (uint8, 0-255)
    """
    # Clip just in case
    prob_map = np.clip(prob_map, 0.0, 1.0)
    
    # Scale and convert to uint8
    gray_8bit = (prob_map * 255).astype(np.uint8)
    return gray_8bit

main_dir = '../results/probability_maps/'
file_list = [i for i in os.listdir(main_dir) if '.npy' in i]

for name in tqdm(file_list):
    prob_map = np.load(f'{main_dir}/{name}')
    gray_8bit = prob_map_to_8bit(prob_map)
    Image.fromarray(gray_8bit).save(f"{main_dir}/{name.replace('.npy','.png')}")
    os.remove(f'{main_dir}/{name}')