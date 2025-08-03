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

from torchvision.ops import sigmoid_focal_loss

import datetime

class args:
    image_size = 512
    learning_rate = 3e-4
    n_epochs = 200
    batch_size = 32
    main_dir = '../data/'
    save_path = '../models/level_3_segmentation_resnet_focal'

target_dict = {
    1:'cancer'
}

image_list = [i for i in os.listdir('../data/level_3/images/') if 'low_res' in i]
        
df = pd.DataFrame({
    'image_name': image_list,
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
    
train_df.to_csv('../data/train_level_3.csv', index=False)
test_df.to_csv('../data/test_level_3.csv', index=False)

train_transform = A.Compose([
    A.PadIfNeeded(
        args.image_size, args.image_size, 
        border_mode=cv2.BORDER_CONSTANT, value=0, 
        position='random', always_apply=True
    ),
    A.RandomCrop(args.image_size, args.image_size, p=1),
    A.RandomResizedCrop(
        args.image_size, args.image_size,
        scale=(.9,1.1),
        ratio=(.9,1.1),
        p=1),
    A.VerticalFlip(p=0.5),  
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Rotate(
        (-90,90),
        border_mode = cv2.BORDER_CONSTANT,
        value=0,
        p=1),
    A.Blur(p=.1),
    A.CLAHE(p=.1),
    A.Equalize(p=.1),
    A.RGBShift(p=.1),
    A.ColorJitter (brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1, always_apply=True),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(transpose_mask=True)
],
    bbox_params=A.BboxParams(format='pascal_voc',label_fields=['class_labels'])
)

val_transform = A.Compose([
    A.PadIfNeeded(args.image_size, args.image_size, border_mode=cv2.BORDER_CONSTANT, value=0, always_apply=True),
    A.CenterCrop(args.image_size, args.image_size, p=1),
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
        blob_name = f"{self.main_dir}/level_3/images/{img_name}"
        img = np.load(blob_name)
        
        masks = []
        blob_name = blob_name.replace('images','masks').replace('.png','.npy')
        blob_name = blob_name.replace('_res','_res_rect')
        masks.append(np.load(blob_name,allow_pickle=True))
        blob_name = blob_name.replace('_res_rect','_res_cancer')
        masks.append(np.load(blob_name,allow_pickle=True))
        
        labels=torch.as_tensor([i+1 for i in range(self.n_targets)], dtype=torch.int64)
        a=np.array(np.tile(np.array(self.df.loc[idx,['x0','y0','x1','y1']]),(self.n_targets,1)),dtype=np.float32)
        bboxes=torch.as_tensor(a)

        if self.transform is not None:
            transformed = self.transform(
                image=np.array(img), 
                bboxes=bboxes,
                #bboxes=target['boxes'],
                masks=masks,#target['masks'],
                class_labels=labels
            )
            img = transformed["image"]
            
            masks=np.array(transformed['masks'])
            masks=torch.tensor(masks,dtype=torch.float32)

        return img, masks
    
    
train_dataset = CancerSegDataset(train_df,args.main_dir,target_dict,transform=train_transform)
test_dataset = CancerSegDataset(test_df,args.main_dir,target_dict, transform=val_transform)

data_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,)

data_loader_test = torch.utils.data.DataLoader(
    test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,)
    #collate_fn=utils.collate_fn)
    
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')



n_targets = len(target_dict)

model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights='DEFAULT')
model.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))

if 'resnet' in args.save_path:
    model = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
    model.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))


loss_fn=torch.nn.BCEWithLogitsLoss(reduction='none')

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=args.learning_rate)

model.to(device)

print('model ready')

def train_one_epoch(epoch_index):
    running_loss = 0.
    last_loss = 0.

    for i, data in enumerate(data_loader):

        inputs, labels = data
        
        inputs = inputs.to(device)
        cancer_mask = labels[:,1].to(device)
        rect_mask = labels[:,0].to(device)
        
        optimizer.zero_grad()

        outputs = model(inputs)
        
        if 'focal' in args.save_path:
            loss = sigmoid_focal_loss(outputs['out'].squeeze(1), cancer_mask)
        else:
            loss = loss_fn(outputs['out'].squeeze(1), cancer_mask)
        loss = (loss*rect_mask).sum()/(1+rect_mask.sum())
        #loss = (loss.sum(dim=(1,2))/(1e-8+rect_mask.sum(dim=(1,2)))).sum()

        loss.backward()

        optimizer.step()

        print('  batch {} loss: {}             '.format(i + 1, loss.item()),end='\r')

    return loss.item()


EPOCHS = args.n_epochs

def main(args):
    best_vloss = 1_000_000.
    
    EPOCHS = args.n_epochs

    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch + 1))

        model.train(True)
        avg_loss = train_one_epoch(epoch)
        
        running_vloss = 0.0

        model.eval()


        with torch.no_grad():
            for i, vdata in enumerate(data_loader_test):
                print(i)
                inputs, labels = vdata
                inputs = inputs.to(device)
                cancer_mask = labels[:,1].to(device)
                rect_mask = labels[:,0].to(device)
                
                outputs = model(inputs)
 
                if 'focal' in args.save_path:
                    loss = sigmoid_focal_loss(outputs['out'].squeeze(1), cancer_mask)
                else:
                    loss = loss_fn(outputs['out'].squeeze(1), cancer_mask)
                loss = (loss*rect_mask).sum()/(1+rect_mask.sum())
                #loss = (loss.sum(dim=(1,2))/(1e-8+rect_mask.sum(dim=(1,2)))).mean()

                running_vloss += loss

        avg_vloss = running_vloss / (i + 1)
        print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

        print('Training vs. Validation Loss')
        print(f'Training : {avg_loss}, Validation : {avg_vloss}')

        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = args.save_path+'_es'
            torch.save(model.state_dict(), model_path)

        torch.save(model.state_dict(), args.save_path)
        
if __name__=='__main__':
    main(args)