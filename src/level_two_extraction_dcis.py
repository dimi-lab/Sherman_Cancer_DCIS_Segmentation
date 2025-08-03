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

import xml.etree.ElementTree as ET

image_size = 520

def parse_annotations(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    rectangles = []
    dcis = []
    cancer = []

    for annotation in root.findall(".//Annotation"):
        annotation_type = annotation.get("Type")
        annotation_name = annotation.get("Name", "").lower()

        if annotation_type == "9":
            continue

        for region in annotation.findall(".//Region"):
            region_type = region.get("Type")

            if region_type == "3":
                continue

            vertices = [(round(float(vertex.get("X"))), round(float(vertex.get("Y")))) 
                        for vertex in region.findall(".//Vertex")]

            if region_type == "1":
                rectangles.append(vertices)
            elif annotation_name == "dcis":
                dcis.append(vertices)
            else:
                cancer.append(vertices)

    return {"rectangles": rectangles, "dcis": dcis, "cancer": cancer}


def create_mask(slide_dims, rectangles, invasive_polygons, dcis_polygons):
    rect_mask = np.zeros(slide_dims, dtype=np.uint8)
    cancer_mask = np.zeros(slide_dims, dtype=np.uint8)
    dcis_mask = np.zeros(slide_dims, dtype=np.uint8)

    # Mark rectangles
    for rectangle in rectangles:
        polygon_np = np.array(rectangle, dtype=np.int32)
        # Handle potential shape mismatch
        if len(polygon_np.shape) == 2 and polygon_np.shape[1] == 2:
            cv2.fillPoly(rect_mask, [polygon_np], 1)  
        else:
            print(f"Skipping invalid polygon: {polygon_np}")

    # Mark invasive cancer polygons
    for polygon in invasive_polygons:
        # Ensure polygon is a numpy array with integer type
        polygon_np = np.array(polygon, dtype=np.int32)
        
        # Handle potential shape mismatch
        if len(polygon_np.shape) == 2 and polygon_np.shape[1] == 2:
            cv2.fillPoly(cancer_mask, [polygon_np], 1) 
        else:
            print(f"Skipping invalid polygon: {polygon_np}")
            
    # Mark invasive cancer polygons
    for polygon in dcis_polygons:
        # Ensure polygon is a numpy array with integer type
        polygon_np = np.array(polygon, dtype=np.int32)
        
        # Handle potential shape mismatch
        if len(polygon_np.shape) == 2 and polygon_np.shape[1] == 2:
            cv2.fillPoly(dcis_mask, [polygon_np], 1)
        else:
            print(f"Skipping invalid polygon: {polygon_np}")

    return rect_mask, cancer_mask, dcis_mask

def adjust_crop(array_shape, crop_coords, crop_size=1024):
    array_width, array_height = array_shape
    x_start, y_start, x_end, y_end = crop_coords

    # Ensure the width and height are at least 1024
    crop_width = x_end - x_start
    crop_height = y_end - y_start

    # Ensure the width is at least 1024 with equal padding
    if crop_width < crop_size:
        extra_width = crop_size - crop_width
        x_start -= extra_width // 2
        x_end += extra_width - (extra_width // 2)

    # Ensure the height is at least 1024 with equal padding
    if crop_height < crop_size:
        extra_height = crop_size - crop_height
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

xml_list = xml_list = [i for i in os.listdir(file_dir) if '.xml' in i]

slide_extension = '.svs'


# DCIS images

file_dir = '/tmp/m271367/sherman_radisky/Rutledge - DCIS/'

xml_list = [i for i in os.listdir(file_dir) if '.xml' in i]

# ACS Images
file_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Participant Images'

xml_list = [i for i in os.listdir(file_dir) if '.xml' in i]

#current_annotations = [i for i in os.listdir('../data/masks/') if '.npy' in i]
#current_names = [i.split(' - ')[0] for i in current_annotations]

#xml_list = [i for i in xml_list if any([j in i for j in current_names])]

slide_extension = '.ndpi'


print(file_dir)

output_dir = "../data/cancer_and_dcis/"

level = 3

missing_list = ['1637590']


scale = int(4**(level-1))

for idx in tqdm(range(len(xml_list))):
    try:
        xml_path = f'{file_dir}/{xml_list[idx]}'

        image_name = xml_list[idx].split('.')[0]
        
        #if image_name not in missing_list:
            #continue
        
        wsi_path = xml_path.replace('.xml',slide_extension)
        print('reading tiff file',flush=True)
        all_widths = []
        with tifffile.TiffFile(wsi_path) as tif:
            for page in tif.pages:
                all_widths.append(page.tags['ImageWidth'].value)
            level_2_idx = np.where([np.round(max(all_widths)/i)==scale for i in all_widths])[0][0]
            image = tif.pages[level_2_idx].asarray()

        print('parsing annotations',flush=True)
        annotation_dict = parse_annotations(xml_path)

        level_2_invasive_polygons = [
            [(x / scale, y / scale) for (x, y) in sublist]
            for sublist in annotation_dict['cancer']
        ]

        level_2_rectangles = [
            [(x / scale, y / scale) for (x, y) in sublist]
            for sublist in annotation_dict['rectangles']
        ]


        level_2_dcis_polygons = [
            [(x / scale, y / scale) for (x, y) in sublist]
            for sublist in annotation_dict['dcis']
        ]

        rect_mask, cancer_mask, dcis_mask = create_mask(image.shape[:2], level_2_rectangles, level_2_invasive_polygons, level_2_dcis_polygons)
        print('creating masks',flush=True)
        for i, rect in enumerate(level_2_rectangles):
            x_coords = [p[0] for p in rect]
            y_coords = [p[1] for p in rect]

            min_x = int(min(x_coords))
            max_x = int(max(x_coords))
            min_y = int(min(y_coords))
            max_y = int(max(y_coords))

            min_y, min_x, max_y, max_x = adjust_crop(image.shape[:2],(min_y,min_x,max_y,max_x),crop_size=image_size)

            low_res_patch = image[min_y:max_y, min_x:max_x]

            np.save(os.path.join(f'{output_dir}/images/', f"level_{level}_patch_{image_name}_{i}.npy"), low_res_patch)

            low_res_cancer_mask = cancer_mask[min_y:max_y, min_x:max_x]
            low_res_rect_mask = rect_mask[min_y:max_y, min_x:max_x]
            low_res_dcis_mask = dcis_mask[min_y:max_y, min_x:max_x]

            np.save(os.path.join(f'{output_dir}/masks/', f"level_{level}_rect_patch_{image_name}_{i}.npy"),low_res_rect_mask)
            np.save(os.path.join(f'{output_dir}/masks/', f"level_{level}_cancer_patch_{image_name}_{i}.npy"),low_res_cancer_mask)
            np.save(os.path.join(f'{output_dir}/masks/', f"level_{level}_dcis_patch_{image_name}_{i}.npy"),low_res_dcis_mask)
    except Exception as e:
        print(e,flush=True)
        print(image_name,flush=True)
        continue