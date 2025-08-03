import os
import pandas as pd
import numpy as np

import albumentations as A
from albumentations.pytorch import ToTensorV2

import cv2
from PIL import Image
import numpy as np
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
import torchvision
import torch

from torchvision.ops import sigmoid_focal_loss
import uuid
import json

from tqdm import tqdm

import datetime

import torch.nn.functional as F


class args:
    image_size = 520
    learning_rate = .001
    n_epochs = 50
    batch_size = 26
    level = 1
    main_dir = '../data/cancer_and_dcis'
    save_path = '../models/cancer_and_dcis'

    
model_dict = {
    2: '../models/cancer_and_dcis_0_2_8035fbad-a05e-4173-8a7d-a1654d7c0d63',
    3: '../models/cancer_and_dcis_0_3_79d71a2a-d7c8-4529-8c46-a2e9f228ae6c'
}

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


val_transform = A.Compose([
    A.PadIfNeeded(args.image_size, args.image_size, border_mode=cv2.BORDER_CONSTANT, value=0, always_apply=True),
    A.CenterCrop(args.image_size, args.image_size, p=1),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

class CancerSegDataset(Dataset):
    def __init__(self, df, main_dir, transform=None):
        self.df = df
        self.transform = transform
        self.main_dir = main_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.image_name.iloc[idx]
        blob_name = f"{self.main_dir}/images/{img_name}"
        img = np.load(blob_name)
        
        masks = []
        blob_name = blob_name.replace('images','masks').replace('.png','.npy')
        blob_name = blob_name.replace('_patch','_rect_patch')
        masks.append(np.load(blob_name,allow_pickle=True))
        blob_name = blob_name.replace('_rect','_cancer')
        masks.append(np.load(blob_name,allow_pickle=True))
        blob_name = blob_name.replace('_cancer','_dcis')
        masks.append(np.load(blob_name,allow_pickle=True))

        if self.transform is not None:
            transformed = self.transform(
                image=np.array(img), 
                masks=masks,
            )
            img = transformed["image"]
            
            masks=np.array(transformed['masks'])
            masks=torch.tensor(masks,dtype=torch.float32)

        return img, masks
    


import numpy as np

for level in [2,3]:
    df = pd.read_csv(f'../data/cancer_and_dcis_level_{level}_data.csv')
    
    test_df = df[df.fold==0].reset_index(drop=True)

    test_dataset = CancerSegDataset(test_df,args.main_dir,transform=val_transform)

    model = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
    model.classifier[4] = torch.nn.Conv2d(256, 1, kernel_size=(1, 1), stride=(1, 1))

    model.load_state_dict(
        torch.load(
            f'../models/{model_dict[level]}',
            map_location=device
        )
    )

    model.to(device)
    model.eval()

    print('model ready')
    
    for i in tqdm(range(len(test_df))):
        with torch.no_grad():
            image_name = test_df.loc[i,'image_name']
            inputs, labels = test_dataset[i]

            inputs = inputs.unsqueeze(0)
            labels = labels.unsqueeze(0)

            inputs = inputs.to(device)
            cancer_mask = labels[:,1].to(device)
            rect_mask = labels[:,0].to(device)

            outputs = model(inputs)

            probs = F.sigmoid(outputs['out'][0]).detach().cpu().numpy()

            np.save(f'../results/cancer_preds/{image_name}',probs)
