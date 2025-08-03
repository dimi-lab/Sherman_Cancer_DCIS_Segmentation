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

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

valid_transform = A.Compose([
    A.Resize(98,98),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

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

pc_model.to(device)

pc_model.eval()


print('model ready')

file_dir='/tmp/m271367/sherman_radisky/Rutledge images/'

xml_list=[i for i in os.listdir(file_dir) if '.xml' in i]

for idx in range(3,len(xml_list)):
    xml_path=f'{file_dir}/{xml_list[idx]}'
    image_id=xml_list[idx].split('.')[0]
    image_path=xml_path.replace('.xml','.svs')

    width_list=[]
    with tifffile.TiffFile(image_path) as tif:
        for page in tif.pages:
            try:
                width_list.append(page.tags['ImageWidth'].value)
            except:
                continue

    target_width = np.sort(width_list)[-2]

    with tifffile.TiffFile(image_path) as tif:
        for page in tif.pages:
            try:
                if page.tags['ImageWidth'].value == target_width:
                    image = page.asarray()
            except:
                continue

    scale_factor=4
    im_size=98*scale_factor
    stride=32

    n_x = int(image.shape[0]/(stride)-2)
    n_y = int(image.shape[1]/(stride)-2)

    pred_array = np.zeros((n_x,n_y))

    y_batch=int(n_y/512)+1
    
    for i in tqdm(range(n_x)):
        batch=[]
        for j in range(n_y):
            tile=image[i*stride:(i*stride+im_size),j*stride:(j*stride+im_size),:]
            input_tile=valid_transform(image=tile)['image']
            batch.append(input_tile)

         
        for b in range(y_batch):
            if b!=y_batch-1:
                input_tensor=torch.tensor(np.array(batch))[512*b:512*(b+1)]
                output=pc_model(input_tensor.to(device))
                output = F.sigmoid(output)
                pred_array[i,512*b:512*(b+1)]=output.detach().cpu().numpy()[:,0]
            else:
                input_tensor=torch.tensor(np.array(batch))[512*b:]
                output=pc_model(input_tensor.to(device))
                output = F.sigmoid(output)
                pred_array[i,512*b:]=output.detach().cpu().numpy()[:,0]

    np.save(f'../data/inference/full_ai_masks/{image_id}.npy',pred_array)
