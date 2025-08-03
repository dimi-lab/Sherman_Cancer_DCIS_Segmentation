import numpy as np

import tifffile

import json

from skimage.color import rgb2gray
from skimage.filters import threshold_otsu

from torchvision.models import vit_b_16, ViT_B_16_Weights
import torch.nn.functional as F
import torchvision
import torch

import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

import pandas as pd

import xml.etree.ElementTree as ET
from skimage import measure

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


val_transform = A.Compose([
    A.Resize(224,224,always_apply=True),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
model.heads.head = torch.nn.Identity()
model.eval()
model.to(device)

class args:
    tile_size = 1024
    cancer_threshold = .5
    file_locations = '../data/all_wsi_mayo.csv'
    save_path = '../data/all_wsi.json'


def load_wsi(file_path):
    with tifffile.TiffFile(file_path) as tif:
        full_image = tif.pages[0].asarray()

    return full_image

def find_tissue(full_image):
    gray = rgb2gray(full_image[::args.tile_size,::args.tile_size])
        
    threshold = threshold_otsu(gray)
        
    mask = gray < threshold

    tissue_locations = np.where(mask)

    n_locations = len(tissue_locations[0])

    return tissue_locations, n_locations




def get_embeddings(file_path):
    full_image = load_wsi(file_path)
    tissue_locations, n_locations = find_tissue(full_image)

    all_embeddings = []
    
    for i in tqdm(range(n_locations)):
        x = tissue_locations[0][i]*args.tile_size
        y = tissue_locations[1][i]*args.tile_size

        tile = full_image[x:x+args.tile_size,y:y+args.tile_size,:]

        if (len(tile)==0)|(tile.shape[0]!=1024)|(tile.shape[1]!=1024):
            continue
            
        model_input = val_transform(image=tile)['image']
        embeddings = model(model_input.unsqueeze(0).to(device))
        all_embeddings.append(embeddings[0].cpu().detach().numpy())

        
    all_embeddings = np.stack(all_embeddings,axis=0)
    
    return np.mean(all_embeddings, axis=0)

target_dict = {
    1:'cancer'
}

if __name__ == '__main__':
    file_locations = pd.read_csv(args.file_locations)

    output = {}

    for file_path in file_locations['file_path']:
        embeddings = get_embeddings(file_path)
        save_name = file_path.split('/')[-1].split('.')[0]
        np.save(
            f'../data/full_embeddings/{save_name}.npy',
            embeddings
        )