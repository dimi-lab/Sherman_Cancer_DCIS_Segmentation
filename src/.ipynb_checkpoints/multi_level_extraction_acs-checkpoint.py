import h5py
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2

from tqdm import tqdm
import timm

import tifffile

import os

import xml.etree.ElementTree as ET
from PIL import ImageDraw, Image
import numpy as np

from shapely import Polygon

import cv2
from shapely.ops import unary_union, polygonize
from shapely.geometry import LineString

from skimage.draw import polygon as draw_polygon
from shapely.geometry import MultiPolygon

import cv2
import numpy as np

import openslide

def load_annotations(xml_path):
    """
    Parse Aperio XML annotations to get rectangle centroids and identify polygons with invasive cancer.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    rectangles = []
    invasive_polygons = []

    # Parse annotation elements
    for annotation in root.findall(".//Region"):
        coordinates = []
        for coord in annotation.findall(".//Vertex"):
            x = float(coord.get('X'))
            y = float(coord.get('Y'))
            coordinates.append((x, y))
        
        # Check the number of vertices
        if len(coordinates) == 4:  # Rectangle
            rectangles.append(coordinates)
        else:  # Non-rectangular polygons
            invasive_polygons.append(coordinates)

    return rectangles, invasive_polygons

import numpy as np


def extract_patch(wsi, rect, size, level=0):
    """
    Extract a square patch from the WSI.
    """
    x_coords = [p[0] for p in rect]
    y_coords = [p[1] for p in rect]
    center = (sum(x_coords) / 4, sum(y_coords) / 4)
    x, y = center
    
    half_size = size // 2
    half_size = ((level+1)**2)*half_size
    region = wsi.read_region((int(x - half_size), int(y - half_size)), level, (size, size))
    return region.convert("RGB")


def create_mask(patch_size, slide_dims, rectangles, invasive_polygons):
    """
    Create a binary mask for the WSI, marking annotated areas and invasive cancer areas.
    """
    rect_mask = np.zeros(slide_dims, dtype=np.uint8)
    cancer_mask = np.zeros(slide_dims, dtype=np.uint8)
    
    half_size = patch_size // 2

    # Mark rectangles
    for rectangle in rectangles:
        polygon_np = np.array(rectangle, dtype=np.int32)
        # Handle potential shape mismatch
        if len(polygon_np.shape) == 2 and polygon_np.shape[1] == 2:
            cv2.fillPoly(rect_mask, [polygon_np], 1)  # Use 2 to indicate invasive cancer
        else:
            print(f"Skipping invalid polygon: {polygon_np}")

    # Mark invasive cancer polygons
    for polygon in invasive_polygons:
        # Ensure polygon is a numpy array with integer type
        polygon_np = np.array(polygon, dtype=np.int32)
        
        # Handle potential shape mismatch
        if len(polygon_np.shape) == 2 and polygon_np.shape[1] == 2:
            cv2.fillPoly(cancer_mask, [polygon_np], 1)  # Use 2 to indicate invasive cancer
        else:
            print(f"Skipping invalid polygon: {polygon_np}")

    return rect_mask, cancer_mask

import numpy as np


def safe_subset_with_padding(mask, x_min, x_max, y_min, y_max):
    """
    Safely extracts a subset of a 2D or 3D numpy array with padding if necessary.

    Parameters:
        mask (numpy.ndarray): The input array (2D or 3D).
        x_min, x_max (int): The range for the first dimension (row axis).
        y_min, y_max (int): The range for the second dimension (column axis).

    Returns:
        numpy.ndarray: The extracted and padded subset, subsampled by a factor of 4 along spatial dimensions.
    """
    if mask.ndim not in [2, 3]:
        raise ValueError("Input mask must be either 2D or 3D.")

    # Determine padding if the subset goes out of bounds
    pad_top = max(0, 0 - y_min)
    pad_left = max(0, 0 - x_min)
    pad_bottom = max(0, y_max - mask.shape[1])
    pad_right = max(0, x_max - mask.shape[0])

    # Extract the valid region
    if mask.ndim == 2:
        subset = mask[max(0, x_min):x_max, max(0, y_min):y_max]
    elif mask.ndim == 3:
        subset = mask[max(0, x_min):x_max, max(0, y_min):y_max, :]

    # Pad the extracted subset
    if mask.ndim == 2:
        subset_padded = np.pad(
            subset,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode='constant',  # Use constant padding with a value of 0
            constant_values=0
        )
        skip=4
    elif mask.ndim == 3:
        subset_padded = np.pad(
            subset,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode='constant',  # Use constant padding with a value of 0
            constant_values=0
        )
        skip=1

    # Subsample the spatial dimensions (stride of 4)
    return subset_padded[::skip, ::skip]
   


# ACS Images 
file_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Participant Images/'
xml_list = [i for i in os.listdir(file_dir) if '.xml' in i]

corrected_list = [i.split(' - ')[0] for i in os.listdir('../data/images/')]
xml_list = [i for i in xml_list if i.split(' - ')[0] in corrected_list]

slide_extension = '.ndpi'


output_dir = "../data/multi_level/"

patch_size = 1024

for idx in tqdm(range(len(xml_list))):
    annotation_path = f'{file_dir}/{xml_list[idx]}'
    image_name = xml_list[idx].split('.')[0]
    wsi_path = annotation_path.replace('.xml',slide_extension)
    
    all_widths = []
    with tifffile.TiffFile(wsi_path) as tiff:
        for page in tiff.pages:
            image_metadata = page.tags
            width = image_metadata['ImageWidth'].value
            all_widths.append(width)
    low_res_index = np.argsort(all_widths)[-2]

    with tifffile.TiffFile(wsi_path) as tiff:
        image = tiff.pages[0].asarray()
    rectangles, invasive_polygons = load_annotations(annotation_path)

    # Dimensions
    highest_resolution_dims = image.shape[:2]
    reduced_resolution_dims = (highest_resolution_dims[0] // 4, highest_resolution_dims[1] // 4)
    
    # Create masks
    high_res_mask = create_mask(patch_size, highest_resolution_dims, rectangles, invasive_polygons)
    low_res_mask = create_mask(patch_size // 4, reduced_resolution_dims, rectangles, invasive_polygons)


    for i, rect in enumerate(rectangles):
        try:
            x_coords = [p[0] for p in rect]
            y_coords = [p[1] for p in rect]
            center = (sum(x_coords) / 4, sum(y_coords) / 4)
            x, y = center
            x = int(x)
            y = int(y)
            
            high_res_patch = Image.fromarray(image[y-512:y+512,x-512:x+512,:])
            high_res_rect_mask = high_res_mask[0][y-512:y+512,x-512:x+512]
            high_res_cancer_mask = high_res_mask[1][y-512:y+512,x-512:x+512]

            high_res_patch.save(os.path.join(f'{output_dir}/images/', f"high_res_patch_{image_name}_{i}.png"))
            np.save(os.path.join(f'{output_dir}/masks/', f"high_res_rect_patch_{image_name}_{i}.npy"),high_res_rect_mask)
            np.save(os.path.join(f'{output_dir}/masks/', f"high_res_cancer_patch_{image_name}_{i}.npy"),high_res_cancer_mask)

        except:
            continue
            
    with tifffile.TiffFile(wsi_path) as tiff:
        image = tiff.pages[low_res_index].asarray()
            
    for i, rect in enumerate(rectangles):
        try:
            x_coords = [p[0] for p in rect]
            y_coords = [p[1] for p in rect]
            center = (sum(x_coords) / 4, sum(y_coords) / 4)
            x, y = center
            x = int(x/4)
            y = int(y/4)
            
            low_res_patch = Image.fromarray(safe_subset_with_padding(image,y-512,y+512,x-512,x+512))
            low_res_rect_mask = safe_subset_with_padding(high_res_mask[0],y*4-512*4,y*4+512*4,x*4-512*4,x*4+512*4)
            low_res_cancer_mask = safe_subset_with_padding(high_res_mask[1],y*4-512*4,y*4+512*4,x*4-512*4,x*4+512*4)

            low_res_patch.save(os.path.join(f'{output_dir}/images/', f"low_res_patch_{image_name}_{i}.png"))
            np.save(os.path.join(f'{output_dir}/masks/', f"low_res_rect_patch_{image_name}_{i}.npy"),low_res_rect_mask)
            np.save(os.path.join(f'{output_dir}/masks/', f"low_res_cancer_patch_{image_name}_{i}.npy"),low_res_cancer_mask)

        except:
            continue
            