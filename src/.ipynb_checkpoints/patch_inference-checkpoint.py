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

import torch.nn.functional as F

valid_transform = A.Compose([
    A.Resize(98,98),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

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

class PatchCamModel(torch.nn.Module):
    def __init__(self, base_model):
        super(PatchCamModel, self).__init__()
        self.base_model=base_model
        self.fc=torch.nn.Linear(2048,1)
        
    def forward(self, x):
        x = self.base_model(x)
        x = x[:,:,1,1]
        out = self.fc(x)
        return out

    
model=timm.create_model('resnet50')

model.fc=torch.nn.Identity()
model.global_pool=torch.nn.Identity()
pc_model=PatchCamModel(model)

pc_model.load_state_dict(
    torch.load(
        '../models/patch_cam_es.pt',
        map_location='cpu'
    )
)

pc_model.eval()

print('model ready')

file_dir='/tmp/m271367/sherman_radisky/Rutledge images/'

xml_list=[i for i in os.listdir(file_dir) if '.xml' in i]

for idx in range(1,len(xml_list)):
    xml_path=f'{file_dir}/{xml_list[idx]}'
    image_path=xml_path.replace('.xml','.svs')

    region_list, _ = get_region_list_3(xml_path)

    coord_array = np.array(region_list[0][0])

    with tifffile.TiffFile(image_path) as tif:
        image_width = tif.pages[0].tags['ImageWidth'].value
        image_length = tif.pages[0].tags['ImageLength'].value
        tile_width = tif.pages[0].tags['TileWidth'].value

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

    scale_factor=4
    im_size=98*scale_factor
    stride=32

    n_x = int(blank_array.shape[0]/(stride)-2)
    n_y = int(blank_array.shape[1]/(stride)-2)

    pred_array = np.zeros((n_x,n_y))

    for i in tqdm(range(n_x)):
        for j in range(n_y):
            tile=blank_array[i*stride:(i*stride+im_size),j*stride:(j*stride+im_size),:]
            input_tile=valid_transform(image=tile)['image'].unsqueeze(0)
            pred = F.sigmoid(pc_model(input_tile))
            pred = pred.detach().numpy()[0][0]
            pred_array[i,j]=pred

    x_min,y_min=np.floor(np.min(coord_array,axis=0))

    mask = np.zeros((blank_array.shape[0], blank_array.shape[1]), dtype=np.uint8)
    for i in range(1,len(region_list[0])):
        sub_poly=[[i-x_min,j-y_min] for i,j in region_list[0][i]]
        sub_poly = np.array(sub_poly, dtype=np.int32)
        sub_poly = sub_poly.reshape((-1, 1, 2))
        cv2.drawContours(mask, [sub_poly], -1, 255, thickness=cv2.FILLED)

    image_id=xml_list[idx].split('.')[0]
    np.save(f'../data/inference/images/{image_id}.npy',blank_array)
    np.save(f'../data/inference/ai_masks/{image_id}.npy',pred_array)
    np.save(f'../data/inference/sherman_masks/{image_id}.npy',mask)
