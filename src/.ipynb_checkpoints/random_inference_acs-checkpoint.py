import os
import openslide

import numpy as np

import matplotlib.pyplot as plt

import albumentations as A
from albumentations.pytorch import ToTensorV2

import cv2
from PIL import Image
import numpy as np
import pandas as pd

import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
import torchvision
import torch

import datetime

from tqdm import tqdm

from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
import random

import openslide

import xml.etree.ElementTree as ET

from skimage import measure
import tifffile



def replace_mask(file_path,region_list,uid,annotation_id,target_dict):
    counter=0
    
    tree = ET.parse(file_path)
    root = tree.getroot()
    

    for region_coords in region_list:
        annotation_id=annotation_id+counter
        counter+=1
                    
        annotation=ET.SubElement(root,'Annotation')
        image_id=ET.SubElement(annotation,'ImageId')
        image_id.text=str(uid)
        regions=ET.SubElement(annotation,'Regions')
        annotation.set('Id',str(annotation_id))
    
        for j,coords in enumerate(region_coords):
            region=ET.SubElement(regions,'Region')
            region.set('DisplayId',str(int(counter)))
            region.set('NegativeROA',str(0))
            vertices=ET.SubElement(region,'Vertices')

            for i,(x,y) in enumerate(coords[::4]):
                if i==0:
                    final_x=x
                    final_y=y
                vertex=ET.SubElement(vertices,'Vertex')
                vertex.set('X',str(int(y)))
                vertex.set('Y',str(int(x)))
                vertex.set('Z',str(int(0)))

                if i==len(coords):
                    vertex=ET.SubElement(vertices,'Vertex')
                    vertex.set('X',str(int(final_y)))
                    vertex.set('Y',str(int(final_x)))
                    vertex.set('Z',str(int(0)))

    return tree, annotation_id

class args:
    image_size = 1024
    learning_rate = 3e-5
    n_epochs = 100
    batch_size = 4
    main_dir = '../data/'
    
target_dict = {
    1:'cancer'
}

val_transform = A.Compose([
    A.Resize(args.image_size, args.image_size,always_apply=True),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

n_targets = len(target_dict)

model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights='DEFAULT')
model.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))

model.load_state_dict(
    torch.load(
        '../models/deeplab_mobilenet_segmentation_rrc_acs_2048_es',
        map_location='cpu'
    )
)

model.eval()

print('model ready')

main_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Participant Images/'
ndpi_list = [i for i in os.listdir(main_dir) if '.ndpi' in i]

training_data = [
    '216668-B02 - 2020-09-20 16.32.48.anonymized.ndpi',
    '229401-B07 - 2020-12-15 23.17.31.anonymized.ndpi',
    '258606-B01 - 2020-09-23 06.52.00.anonymized.ndpi',
    '265076-B07 - 2020-09-23 16.48.27.anonymized.ndpi',
    '280202-B01 - 2020-09-23 23.40.34.anonymized.ndpi',
    '299187-B02 - 2020-12-16 03.54.30.anonymized.ndpi',
    '304977-B10 - 2020-09-26 00.25.07.anonymized.ndpi',
    '336947-B01 - 2020-09-29 00.09.48.anonymized.ndpi',
    '338430-B01 - 2020-09-29 00.34.22.anonymized.ndpi',
    '351862-B06 - 2020-09-29 04.35.05.anonymized.ndpi',
    '366212-B03 - 2020-12-18 16.26.44.anonymized.ndpi'
]

ndpi_list = [i for i in ndpi_list if i not in training_data]

n_tiles = 100

for name in ndpi_list:
    try:
        ndpi_file_path = f'{main_dir}/{name}'
        
        with tifffile.TiffFile(ndpi_file_path) as tif:
            full_image = tif.pages[0].asarray()
            
        gray = rgb2gray(full_image[::512,::512])
        
        threshold = threshold_otsu(gray)
        
        mask = gray < threshold
        
        idx_list = random.sample(range(len(np.where(mask)[0])),n_tiles)
        
        all_contours = []

        for idx in idx_list:
            x=np.where(mask)[0][idx]*512
            y=np.where(mask)[1][idx]*512

            tile_size=1024
            img = full_image[x:x+tile_size,y:y+tile_size,:]

            stride=512
            image_size=1024
            holdout_transform = A.Compose([
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
                ToTensorV2(transpose_mask=True)
            ])
            input_image = holdout_transform(image=img)['image']

            n_x = int(input_image.shape[1]/stride)-1
            n_y = int(input_image.shape[2]/stride)-1

            probs = np.zeros((input_image.shape[1],input_image.shape[2]))
            counts = np.zeros((input_image.shape[1],input_image.shape[2]))

            for i in tqdm(range(n_x)):
                for j in range(n_y):
                    tile = input_image[:,i*stride:i*stride+image_size,j*stride:j*stride+image_size]
                    o = model(tile.unsqueeze(0)) 
                    probs[i*stride:i*stride+image_size,j*stride:j*stride+image_size] += F.sigmoid(o['out'].detach())[0][0].numpy()
                    counts[i*stride:i*stride+image_size,j*stride:j*stride+image_size] += 1

            ai_mask = (probs/counts)

            contours = measure.find_contours(ai_mask>.5, 0.5)

            contours = [np.array([x,y])+c for c in contours]

            contours.append(
                np.array([
                    [x,y],
                    [x,y],
                    [x,y],
                    [x,y],
                    [x,y+tile_size],
                    [x,y+tile_size],
                    [x,y+tile_size],
                    [x,y+tile_size],
                    [x,y+tile_size],
                    [x+tile_size,y+tile_size],
                    [x+tile_size,y+tile_size],
                    [x+tile_size,y+tile_size],
                    [x+tile_size,y+tile_size],
                    [x+tile_size,y],
                    [x+tile_size,y],
                    [x+tile_size,y],
                    [x+tile_size,y],
                    [x,y],
                    [x,y],
                    [x,y],
                    [x,y]
                ])
            )

            all_contours.extend(contours)

        save_name = ndpi_file_path.split('/')[-1].split(' - ')[0]

        xml_tree,_ = replace_mask(
            '../data/blank_tracing.xml',
            [all_contours],
            304977,
            134012034,
            target_dict,
        )
        
        save_path=f'../data/ai_predictions/{save_name}.xml'
        xml_tree.write(save_path, encoding="utf-8", xml_declaration=True)

        save_path=f'/tmp/m271367/sherman_radisky/24-006496 - ML ACS/ai_predictions/{save_name}.xml'
        xml_tree.write(save_path, encoding="utf-8", xml_declaration=True)
        
    except Exception as e:
        print(e)
        print(name)
        continue