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

def get_region_list_3(file_path):
    tree = ET.parse(file_path)
    root = tree.getroot()

    region_list=[]
    negativeroa_list=[]
    for idx, item in enumerate(root):
        regions=[]
        negativeroas=[]
        for idx_2,region in enumerate(item.findall('.//Region')):
            xs=[]
            ys=[]
            for idx_3,log_element in enumerate(region.findall('.//Vertex')):
                xs.append(int(log_element.attrib['X'].split('.')[0]))
                ys.append(int(log_element.attrib['Y'].split('.')[0]))
            regions.append(list(zip(xs,ys)))
            try:
                negativeroas.append(region.attrib['NegativeROA'])
            except:
                negativeroas.append(1)
        region_list.append(regions)
        negativeroa_list.append(negativeroas)

    return region_list, negativeroa_list

file_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Participant Images'

xml_list = [i for i in os.listdir(file_dir) if '.xml' in i]

current_annotations = [i for i in os.listdir('../data/masks/') if '.npy' in i]
current_names = [i.split(' - ')[0] for i in current_annotations]

xml_list = [i for i in xml_list if not any([j in i for j in current_names])]

for idx in range(len(xml_list)):
    xml_path=f'{file_dir}/{xml_list[idx]}'
    image_path=xml_path.replace('.xml','.ndpi')
    region_list, _ = get_region_list_3(xml_path)
    poly_list=region_list[0]
        
    counter=0
    
    with tifffile.TiffFile(image_path) as tif:
        fh = tif.filehandle
        full_image = tif.pages[0].asarray()
    
    with tifffile.TiffFile(image_path) as tif:
        fh = tif.filehandle
        full_image = tif.pages[0].asarray()
        
    for poly in poly_list:
        if len(poly)==4:
            counter+=1
            coord_array=np.array(poly)

            x_start,y_start=np.floor(np.min(coord_array,axis=0))
            x_stop,y_stop=np.ceil(np.max(coord_array,axis=0))

            x_start = int(x_start/4)
            y_start = int(y_start/4)
            x_stop = int(x_stop/4)
            y_stop = int(y_stop/4)
            
            blank_array = full_image[y_start:y_stop,x_start:x_stop]

            x_min,y_min=np.floor(np.min(coord_array,axis=0))

            mask = np.zeros((blank_array.shape[0], blank_array.shape[1]), dtype=np.uint8)
            full_poly_list=[]

            for i in range(1,len(poly_list)):
                sub_poly=[[i-x_min,j-y_min] for i,j in region_list[0][i]]
                if len(sub_poly)>4:
                    lines=[LineString(Polygon(sub_poly).exterior.coords)]
                    sub_poly_list=list(polygonize(unary_union(lines)))
                    poly=unary_union(sub_poly_list)
                    full_poly_list.append(poly)

            full_poly=unary_union(full_poly_list)

            min_x,min_y=np.min(coord_array,axis=0)
            max_x,max_y=np.max(coord_array,axis=0)

            poly_width=max_x-min_x
            poly_height=max_y-min_y

            mask = np.zeros((poly_height, poly_width), dtype=np.uint8)

            for poly in full_poly_list:
                if isinstance(poly, MultiPolygon):
                    for polygon in poly.geoms:
                        exterior_coords=np.array(polygon.exterior.coords)
                        r,c=draw_polygon(exterior_coords[:,1],exterior_coords[:,0], mask.shape)
                        mask[r,c]=1
                else:
                    exterior_coords=np.array(poly.exterior.coords)
                    r,c=draw_polygon(exterior_coords[:,1],exterior_coords[:,0], mask.shape)
                    mask[r,c]=1

            np.save(
                f'../data/images/{xml_list[idx].split(".")[0]}_{counter}.npy',
                blank_array
            )

            np.save(
                f'../data/masks/{xml_list[idx].split(".")[0]}_{counter}.npy',
                mask
            )