import os
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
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

import datetime


image_list = [i for i in os.listdir('../data/multi_level/images/') if 'low_res' in i]

new_image_list = []
for image_name in image_list:
    try:
        mask_path = f'../data/multi_level/masks/{image_name}'
        mask_path = mask_path.replace('.png','.npy')
        cancer_mask = np.load(mask_path.replace('res_','res_cancer_'))
        rect_mask = np.load(mask_path.replace('res_','res_rect_'))
        if (cancer_mask.shape==(1024,1024)) & (rect_mask.shape==(1024,1024)):
            new_image_list.append(image_name)
    except:
        continue
        
df = pd.DataFrame({
    'image_name': new_image_list,
    'x0':0,
    'y0':0,
    'x1':1,
    'y1':1
})

df['image_id'] = [i.split('_')[-2] for i in df.image_name]

gss = GroupKFold(n_splits=5)
for fold, (train_index, test_index) in enumerate(gss.split(df, df.image_id,df.image_id)):
    train_df = df.loc[train_index,:].reset_index(drop=True)
    test_df = df.loc[test_index,:].reset_index(drop=True)
    #train_df.to_csv(f'../data/train_df_{fold}.csv', index=False)
    #test_df.to_csv(f'../data/test_df_{fold}.csv', index=False)
    
train_df.to_csv('../data/train_multi_res_df.csv', index=False)
test_df.to_csv('../data/test_multi_res_df.csv', index=False)

class args:
    image_size = 1024
    learning_rate = 3e-4
    n_epochs = 100
    batch_size = 4
    main_dir = '../data/'
    save_path = '../models/multi_res_seg'
    
target_dict = {
    1:'cancer'
}

train_transform = A.Compose([
    #A.PadIfNeeded(args.image_size, args.image_size, border_mode=cv2.BORDER_CONSTANT, value=0, always_apply=True),
    #A.RandomCrop(args.image_size, args.image_size, p=1),
    #A.VerticalFlip(p=0.5),  
    #A.HorizontalFlip(p=0.5),
    #A.RandomRotate90(p=0.5),
    #A.Blur(p=.1),
    #A.CLAHE(p=.1),
    #A.Equalize(p=.1),
    #A.RGBShift(p=.1),
    #A.ColorJitter (brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1, always_apply=True),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(transpose_mask=True)
],
    bbox_params=A.BboxParams(format='pascal_voc',label_fields=['class_labels'])
)

val_transform = A.Compose([
    #A.PadIfNeeded(args.image_size, args.image_size, border_mode=cv2.BORDER_CONSTANT, value=0, always_apply=True),
    #A.RandomCrop(args.image_size, args.image_size, p=1),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
],
    bbox_params=A.BboxParams(format='pascal_voc',label_fields=['class_labels'])
)

class CancerSegDataset(Dataset):
    def __init__(self, df, main_dir, target_dict, transform=None):
        self.df = df
        self.transform = transform
        self.main_dir = main_dir
        self.target_dict = target_dict
        self.n_targets = int(len(self.target_dict))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.image_name.iloc[idx]
        blob_name = f"{self.main_dir}/multi_level/images/{img_name}"
        low_img = np.array(Image.open(blob_name),dtype=np.uint8)
        
        low_masks = []
        mask_name = blob_name.replace('images','masks').replace('.png','.npy')
        mask_name = mask_name.replace('_res','_res_rect')
        low_masks.append(np.load(mask_name,allow_pickle=True))
        mask_name = mask_name.replace('_res_rect','_res_cancer')
        low_masks.append(np.load(mask_name,allow_pickle=True))
        
        labels=torch.as_tensor([i+1 for i in range(self.n_targets)], dtype=torch.int64)
        a=np.array(np.tile(np.array(self.df.loc[idx,['x0','y0','x1','y1']]),(self.n_targets,1)),dtype=np.float32)
        bboxes=torch.as_tensor(a)

        if self.transform is not None:
            transformed = self.transform(
                image=np.array(low_img), 
                bboxes=bboxes,
                #bboxes=target['boxes'],
                masks=low_masks,#target['masks'],
                class_labels=labels
            )
            low_img = transformed["image"]
            
            low_masks=np.array(transformed['masks'])
            low_masks=torch.tensor(low_masks,dtype=torch.float32)
            
        blob_name = blob_name.replace('low','high')
        high_img = np.array(Image.open(blob_name),dtype=np.uint8)
        
        high_masks = []
        mask_name = blob_name.replace('images','masks').replace('.png','.npy')
        mask_name = mask_name.replace('_res','_res_rect')
        high_masks.append(np.load(mask_name,allow_pickle=True))
        mask_name = mask_name.replace('_res_rect','_res_cancer')
        high_masks.append(np.load(mask_name,allow_pickle=True))
        
        labels=torch.as_tensor([i+1 for i in range(self.n_targets)], dtype=torch.int64)
        a=np.array(np.tile(np.array(self.df.loc[idx,['x0','y0','x1','y1']]),(self.n_targets,1)),dtype=np.float32)
        bboxes=torch.as_tensor(a)

        if self.transform is not None:
            transformed = self.transform(
                image=np.array(high_img), 
                bboxes=bboxes,
                #bboxes=target['boxes'],
                masks=high_masks,#target['masks'],
                class_labels=labels
            )
            high_img = transformed["image"]
            
            high_masks=np.array(transformed['masks'])
            high_masks=torch.tensor(high_masks,dtype=torch.float32)

        return low_img, low_masks, high_img, high_masks
    
train_dataset = CancerSegDataset(train_df,args.main_dir,target_dict,transform=train_transform)
test_dataset = CancerSegDataset(test_df,args.main_dir,target_dict, transform=val_transform)

data_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,)

data_loader_test = torch.utils.data.DataLoader(
    test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,)
    #collate_fn=utils.collate_fn)
    
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torchvision.transforms import Resize


import torch
import torchvision.models.segmentation as models
from torchvision.models.mobilenetv2 import mobilenet_v2
from custom_model import get_high_res_model, TwoStageSegmentation

high_res_model = get_high_res_model()

low_res_model = models.deeplabv3_mobilenet_v3_large(pretrained=True)

low_res_model.classifier[4] = nn.Conv2d(
    in_channels=256, out_channels=1, kernel_size=1
)

loss_fn=torch.nn.BCEWithLogitsLoss(reduction='none')

low_res_params = [p for p in low_res_model.parameters() if p.requires_grad]
low_res_optimizer = torch.optim.Adam(low_res_params, lr=args.learning_rate)

high_res_params = [p for p in high_res_model.parameters() if p.requires_grad]
high_res_optimizer = torch.optim.Adam(high_res_params, lr=args.learning_rate)

high_res_model.to(device)
low_res_model.to(device)

print('model ready')


def train_one_epoch(epoch_index):
    running_loss = 0.
    last_loss = 0.

    for i, data in enumerate(data_loader):

        low_img, low_masks, high_img, high_masks = data
        
        low_img = low_img.to(device)
        low_cancer_mask = low_masks[:,1].to(device)
        low_rect_mask = low_masks[:,0].to(device)
        
        high_img = high_img.to(device)
        high_cancer_mask = high_masks[:,1].to(device)
        high_rect_mask = high_masks[:,0].to(device)
        
        low_res_optimizer.zero_grad()
        high_res_optimizer.zero_grad()

        low_outputs = low_res_model(low_img)['out']
        
        low_loss = loss_fn(low_outputs.squeeze(1), low_cancer_mask)
        low_loss = (low_loss*high_rect_mask).sum()/(1+low_rect_mask.sum())
        
        low_loss.backward(retain_graph=True)
        low_res_optimizer.step()
        
        _, _, low_h, low_w = low_outputs.shape
        center_y, center_x = low_h // 2, low_w // 2
        crop_size = min(low_h, low_w) // 8
        cropped_low_res = low_outputs[
            :, :, center_y - crop_size : center_y + crop_size, center_x - crop_size : center_x + crop_size
        ]

        high_h, high_w = high_img.shape[2], high_img.shape[3]
        resized_low_res = F.interpolate(cropped_low_res, size=(high_h, high_w), mode="bilinear", align_corners=False)

        combined_input = torch.cat([high_img, resized_low_res], dim=1)  # Shape: [B, 4, H, W]
        
        high_outputs = high_res_model(combined_input)
        
        high_loss = loss_fn(high_outputs['out'].squeeze(1), high_cancer_mask)
        high_loss = (high_loss*high_rect_mask).sum()/(1+high_rect_mask.sum())
        
        high_loss.backward()
        high_optimizer.step()

        print('  batch {} loss: {}             '.format(i + 1, loss.item()),end='\r')

    return loss.item()


EPOCHS = args.n_epochs

def main(args):
    best_vloss = 1_000_000.
    
    EPOCHS = args.n_epochs

    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch + 1))

        low_res_model.train(True)
        high_res_model.train(True)
        avg_loss = train_one_epoch(epoch)
        
        running_vloss = 0.0

        low_res_model.eval()
        high_res_model.eval()

        with torch.no_grad():
            for i, vdata in enumerate(data_loader_test):
                print(i)
                low_img, low_masks, high_img, high_masks = vdata

                low_img = low_img.to(device)
                low_cancer_mask = low_masks[:,1].to(device)
                low_rect_mask = low_masks[:,0].to(device)

                high_img = high_img.to(device)
                high_cancer_mask = high_masks[:,1].to(device)
                high_rect_mask = high_masks[:,0].to(device)


                low_outputs = low_res_model(low_img)['out']

                low_loss = loss_fn(low_outputs.squeeze(1), low_cancer_mask)
                low_loss = (low_loss*high_rect_mask).sum()/(1+low_rect_mask.sum())

                _, _, low_h, low_w = low_outputs.shape
                center_y, center_x = low_h // 2, low_w // 2
                crop_size = min(low_h, low_w) // 8
                cropped_low_res = low_outputs[
                    :, :, center_y - crop_size : center_y + crop_size, center_x - crop_size : center_x + crop_size
                ]

                high_h, high_w = high_img.shape[2], high_img.shape[3]
                resized_low_res = F.interpolate(cropped_low_res, size=(high_h, high_w), mode="bilinear", align_corners=False)

                combined_input = torch.cat([high_img, resized_low_res], dim=1)  # Shape: [B, 4, H, W]

                high_outputs = high_res_model(combined_input)

                high_loss = loss_fn(high_outputs['out'].squeeze(1), high_cancer_mask)
                high_loss = (high_loss*high_rect_mask).sum()/(1+high_rect_mask.sum())

                loss = low_loss + high_loss

                running_vloss += loss

        avg_vloss = running_vloss / (i + 1)
        print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

        print('Training vs. Validation Loss')
        print(f'Training : {avg_loss}, Validation : {avg_vloss}')

        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = args.save_path+'low_res_es'
            torch.save(low_res_model.state_dict(), model_path)
            model_path = args.save_path+'high_res_es'
            torch.save(high_res_model.state_dict(), model_path)

        model_path = args.save_path+'low_res'
        torch.save(low_res_model.state_dict(), model_path)
        model_path = args.save_path+'high_res'
        torch.save(high_res_model.state_dict(), model_path)
        
if __name__=='__main__':
    main(args)