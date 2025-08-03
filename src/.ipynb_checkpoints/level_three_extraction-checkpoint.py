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


import numpy as np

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

def create_mask(slide_dims, rectangles, invasive_polygons):
    rect_mask = np.zeros(slide_dims, dtype=np.uint8)
    cancer_mask = np.zeros(slide_dims, dtype=np.uint8)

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

def adjust_crop(array_shape, crop_coords, image_size=512):
    array_width, array_height = array_shape
    x_start, y_start, x_end, y_end = crop_coords

    # Ensure the width and height are at least 1024
    crop_width = x_end - x_start
    crop_height = y_end - y_start

    # Ensure the width is at least 1024 with equal padding
    if crop_width < image_size:
        extra_width = image_size - crop_width
        x_start -= extra_width // 2
        x_end += extra_width - (extra_width // 2)

    # Ensure the height is at least 1024 with equal padding
    if crop_height < image_size:
        extra_height = image_size - crop_height
        y_start -= extra_height // 2
        y_end += extra_height - (extra_height // 2)

    # Ensure the crop is within the bounds of the array
    if x_start < 0:
        shift = -x_start
        x_start += shift
        x_end += shift
    if y_start < 0:
        shift = -y_start
        y_start += shift
        y_end += shift
    if x_end > array_width:
        shift = x_end - array_width
        x_end -= shift
        x_start -= shift
    if y_end > array_height:
        shift = y_end - array_height
        y_end -= shift
        y_start -= shift

    return x_start, y_start, x_end, y_end

# Sherman Cancer Annotations
file_dir='/tmp/m271367/sherman_radisky/Rutledge images/'

xml_list = ['1634635.xml',
 '1634651.xml',
 '1635377.xml',
 '1636099.xml',
 '1636742.xml',
 '1636743.xml',
 '1636744.xml',
 '1637383.xml',
 '1637528.xml',
 '1637532.xml',
 '1637537.xml',
 '1637539.xml',
 '1637550.xml',
 '1637551.xml',
 '1637552.xml',
 '1637553.xml',
 '1637558.xml',
 '1637559.xml']

slide_extension = '.svs'

# DCIS images

file_dir = '/tmp/m271367/sherman_radisky/Rutledge - DCIS/'

xml_list = [i for i in os.listdir(file_dir) if '.xml' in i]


file_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Participant Images'

xml_list = [i for i in os.listdir(file_dir) if '.xml' in i]

current_annotations = [i for i in os.listdir('../data/masks/') if '.npy' in i]
current_names = [i.split(' - ')[0] for i in current_annotations]

xml_list = [i for i in xml_list if any([j in i for j in current_names])]

slide_extension = '.ndpi'


output_dir = "../data/level_3/"

level = 3

for idx in tqdm(range(len(xml_list))):
    try:
        annotation_path = f'{file_dir}/{xml_list[idx]}'

        image_name = xml_list[idx].split('.')[0]
        wsi_path = annotation_path.replace('.xml',slide_extension)

        all_widths = []
        with tifffile.TiffFile(wsi_path) as tif:
            for page in tif.pages:
                all_widths.append(page.tags['ImageWidth'].value)
            level_2_idx = np.where([np.round(max(all_widths)/i)==16 for i in all_widths])[0][0]
            image = tif.pages[level_2_idx].asarray()

        rectangles, invasive_polygons = load_annotations(annotation_path)

        level_2_invasive_polygons = [
            [(x / 16, y / 16) for (x, y) in sublist]
            for sublist in invasive_polygons
        ]

        level_2_rectangles = [
            [(x / 16, y / 16) for (x, y) in sublist]
            for sublist in rectangles
        ]

        rect_mask, cancer_mask = create_mask(image.shape[:2], level_2_rectangles, level_2_invasive_polygons)

        for i, rect in enumerate(level_2_rectangles):
            x_coords = [p[0] for p in rect]
            y_coords = [p[1] for p in rect]

            min_x = int(min(x_coords))
            max_x = int(max(x_coords))
            min_y = int(min(y_coords))
            max_y = int(max(y_coords))

            min_y, min_x, max_y, max_x = adjust_crop(image.shape[:2],(min_y,min_x,max_y,max_x))

            low_res_patch = image[min_y:max_y, min_x:max_x]

            np.save(os.path.join(f'{output_dir}/images/', f"low_res_patch_{image_name}_{i}.npy"), low_res_patch)

            low_res_cancer_mask = cancer_mask[min_y:max_y, min_x:max_x]
            low_res_rect_mask = rect_mask[min_y:max_y, min_x:max_x]

            np.save(os.path.join(f'{output_dir}/masks/', f"low_res_rect_patch_{image_name}_{i}.npy"),low_res_rect_mask)
            np.save(os.path.join(f'{output_dir}/masks/', f"low_res_cancer_patch_{image_name}_{i}.npy"),low_res_cancer_mask)
    except:
        print(annotation_path)
        continue