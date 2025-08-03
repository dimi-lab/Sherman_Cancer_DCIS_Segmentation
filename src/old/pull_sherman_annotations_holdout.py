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

file_dir='/tmp/m271367/sherman_radisky/Rutledge images/'

xml_list=[i for i in os.listdir(file_dir) if '.xml' in i]

for idx in range(len(xml_list)):
    if xml_list[idx] not in ['1637632.xml','1637633.xml']:
        continue
    xml_path=f'{file_dir}/{xml_list[idx]}'
    image_path=xml_path.replace('.xml','.svs')
    region_list, _ = get_region_list_3(xml_path)
    poly_list=region_list[0]

    with tifffile.TiffFile(image_path) as tif:
        image_width = tif.pages[0].tags['ImageWidth'].value
        image_length = tif.pages[0].tags['ImageLength'].value
        tile_width = tif.pages[0].tags['TileWidth'].value
        
    counter=0
    for poly in poly_list:
        if len(poly)==4:
            counter+=1
            coord_array=np.array(poly)

            x_start,y_start=np.floor(np.min(coord_array,axis=0)/tile_width)
            x_stop,y_stop=np.ceil(np.max(coord_array,axis=0)/tile_width)

            n_tiles_x=np.ceil(image_width/tile_width)
            n_tiles_y=np.ceil(image_length/tile_width)

            index_list=[]
            for j in range(int(y_start),int(y_stop)+1):
                index_list.append([i for i in range(int((j*n_tiles_x+x_start)),int((j*n_tiles_x+x_stop+1)))])

            with tifffile.TiffFile(image_path) as tif:
                fh = tif.filehandle
                page = tif.pages[0]

                blank_array=np.zeros(
                    (tile_width*len(index_list), tile_width*len(index_list[0]), 3),
                    dtype=np.uint16
                )
                for j, row in enumerate(index_list):
                    count=0
                    for index, (offset, bytecount) in enumerate(
                        zip(page.dataoffsets[row[0]:(row[-1]+1)], page.databytecounts[row[0]:(row[-1]+1)])
                    ):
                        _ = fh.seek(offset)
                        data = fh.read(bytecount)
                        tile, indices, shape = page.decode(
                            data, index, jpegtables=page.jpegtables
                        )
                        blank_array[j*tile_width:(j+1)*tile_width,count*tile_width:(count+1)*tile_width,:]=tile[0,:,:,:]
                        count+=1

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

            crop_x=int(x_min-x_start*tile_width)
            crop_y=int(y_min-y_start*tile_width)
            poly_x=int(max_x-x_min)
            poly_y=int(max_y-y_min)

            np.save(
                f'../data/holdout_images/{xml_list[idx].split(".")[0]}_{counter}.npy',
                blank_array[crop_y:(crop_y+poly_y),crop_x:(crop_x+poly_x),:]
            )

            np.save(
                f'../data/holdout_masks/{xml_list[idx].split(".")[0]}_{counter}.npy',
                mask
            )