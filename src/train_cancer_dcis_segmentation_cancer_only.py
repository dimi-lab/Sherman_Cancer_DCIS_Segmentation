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

class args:
    image_size = 520
    learning_rate = .001
    n_epochs = 3
    batch_size = 26
    level = 1
    main_dir = '../data/cancer_and_dcis' 
    save_path = '../models/test_training_models/cancer_and_dcis' #模型保存路径

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

#-------------------------数据增强模块------------------------

#训练数据增强（随机裁剪、缩放、旋转、高斯噪声、颜色抖动）
train_transform = A.Compose([
    A.PadIfNeeded(
        args.image_size, args.image_size, 
        border_mode=cv2.BORDER_CONSTANT, value=0, 
        position='random', always_apply=True
    ),
    A.RandomCrop(args.image_size, args.image_size, p=1),
    A.RandomResizedCrop(args.image_size, args.image_size,scale=(.9,1),ratio=(.9,1.1),p=1),
    A.VerticalFlip(p=0.5),  
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RGBShift(p=.2),
    A.GaussNoise(p=.2),
    #A.Rotate((-90,90),border_mode = cv2.BORDER_CONSTANT,value=0,p=1),
    A.ColorJitter (brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1, always_apply=True),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(transpose_mask=True)
])

#验证数据增强
val_transform = A.Compose([
    A.PadIfNeeded(args.image_size, args.image_size, border_mode=cv2.BORDER_CONSTANT, value=0, always_apply=True),
    A.CenterCrop(args.image_size, args.image_size, p=1),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

#数据集定义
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
    

def train_one_epoch(epoch_index, model, data_loader, optimizer,scheduler=None):
    model.train()
    running_loss = 0.
    last_loss = 0.

    for i, data in enumerate(data_loader):

        inputs, labels = data
        
        inputs = inputs.to(device)
        cancer_mask = labels[:,1].to(device)
        rect_mask = labels[:,0].to(device)
        
        optimizer.zero_grad()

        outputs = model(inputs)
    
        loss = sigmoid_focal_loss(outputs['out'], cancer_mask.unsqueeze(1))
            
        loss = (loss*rect_mask.unsqueeze(1)).sum()/(1+rect_mask.unsqueeze(1).sum())
        
        loss.backward()

        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        running_loss += loss.item()
        
    return running_loss/(i+1), model, scheduler

def evaluate(model, data_loader):
    running_vloss = 0.0

    model.eval()

    with torch.no_grad():
        for i, vdata in enumerate(data_loader):
            inputs, labels = vdata
            inputs = inputs.to(device)
            cancer_mask = labels[:,1].to(device)
            rect_mask = labels[:,0].to(device)

            outputs = model(inputs)

            loss = sigmoid_focal_loss(outputs['out'], cancer_mask.unsqueeze(1))

            loss = (loss*rect_mask.unsqueeze(1)).sum()/(1+rect_mask.unsqueeze(1).sum())

            running_vloss += loss.item()

    avg_vloss = running_vloss / (i + 1)
    
    return avg_vloss
    

def main(args):
    for fold in range(5):
        for learning_rate in [.0005]:
            args.learning_rate = learning_rate

            for level in [2,3]:
                args.level = level
                job_id = str(uuid.uuid4())

                out_dict = {}

                out_dict['parameters']={
                    'learning_rate':float(args.learning_rate),
                    'job_id':job_id,
                    'epochs':args.n_epochs,
                    'level':args.level,
                    'type':'cancer_only',
                    'cv_full':'cv'
                }

                metadata = pd.read_csv(f'../data/cancer_and_dcis_level_{args.level}_data.csv')

                train_df = metadata[metadata.fold!=fold].reset_index(drop=True)
                test_df = metadata[metadata.fold==fold].reset_index(drop=True)

                train_dataset = CancerSegDataset(train_df,args.main_dir,transform=train_transform)
                test_dataset = CancerSegDataset(test_df,args.main_dir,transform=val_transform)

                data_loader = torch.utils.data.DataLoader(
                    train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,)

                data_loader_test = torch.utils.data.DataLoader(
                    test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,)

                model = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
                model.classifier[4] = torch.nn.Conv2d(256, 1, kernel_size=(1, 1), stride=(1, 1))

                model.to(device)

                params = [p for p in model.parameters() if p.requires_grad]

                optimizer = torch.optim.Adam(params, lr=args.learning_rate/10)

                scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer, 
                    max_lr=args.learning_rate, 
                    steps_per_epoch=len(data_loader), epochs=args.n_epochs)

                best_vloss = 1_000_000.

                all_eval = []
                for epoch in tqdm(range(args.n_epochs)):
                    print('EPOCH {}:'.format(epoch + 1),flush=True)

                    avg_loss, model, scheduler = train_one_epoch(epoch,model,data_loader, optimizer,scheduler)
                    avg_vloss = evaluate(model,data_loader_test)

                    print('LOSS train {} valid {}'.format(avg_loss, avg_vloss),flush=True)

                    print('Training vs. Validation Loss',flush=True)
                    print(f'Training : {avg_loss}, Validation : {avg_vloss}',flush=True)

                    if avg_vloss < best_vloss:
                        best_vloss = avg_vloss

                    all_eval.append(float(avg_vloss))
                    out_dict['val_loss'] = all_eval

                    with open(f'../results/hpt/{fold}_{args.level}_{job_id}.json','w') as f:
                        json.dump(out_dict,f)

                    model_path = f"{args.save_path}_{fold}_{args.level}_{job_id}"
                    torch.save(model.state_dict(), model_path)
            
if __name__=='__main__':
    main(args)
    
