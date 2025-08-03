import h5py
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2

from tqdm import tqdm
import timm

from sklearn.metrics import roc_auc_score
import numpy as np

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
num_epochs=50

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

train_transform = A.Compose([
    A.RandomResizedCrop(98,98,scale=(.9,1.1),ratio=(.9,1.1)),
    A.HorizontalFlip(.5),
    A.VerticalFlip(.5),
    A.RandomRotate90(.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2, always_apply=True),
    A.Blur(p=.5),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

valid_transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

model=timm.create_model('resnet50')
model.load_state_dict(
    torch.load(
        '../models/resnet50_base.pth',
        map_location=device
    )
)


model.fc=torch.nn.Identity()
model.global_pool=torch.nn.Identity()
pc_model=PatchCamModel(model)

#model.fc=torch.nn.Linear(2048,1)
#pc_model=model

pc_model.to(device)

print('model ready')

class H5Dataset(Dataset):
    def __init__(self, h5_image_path, h5_label_path, transform = None, X_key='x', Y_key='y'):
        self.h5_images = h5py.File(h5_image_path, 'r')
        self.h5_labels = h5py.File(h5_label_path, 'r')
        
        self.X_data = self.h5_images[X_key]
        self.Y_data = self.h5_labels[Y_key]

        self.transform=transform
        
        self.data_len = self.X_data.shape[0]

    def __len__(self):
        return self.data_len

    def __getitem__(self, idx):
        X = self.transform(image=self.X_data[idx])['image']
        y = torch.tensor(self.Y_data[idx])
        return X, y

    def close(self):
        self.h5_file.close()
        
        
h5_image_path = '../data/camelyonpatch_level_2_split_train_x.h5'
h5_label_path = '../data/camelyonpatch_level_2_split_train_y.h5'
train_dataset = H5Dataset(h5_image_path,h5_label_path,transform=train_transform)

h5_image_path = '../data/camelyonpatch_level_2_split_valid_x.h5'
h5_label_path = '../data/camelyonpatch_level_2_split_valid_y.h5'
valid_dataset = H5Dataset(h5_image_path,h5_label_path,transform=valid_transform)

train_dataloader = DataLoader(train_dataset, batch_size=512, shuffle=True, num_workers=4)
valid_dataloader = DataLoader(valid_dataset, batch_size=512, shuffle=True, num_workers=4)


params = [p for p in pc_model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=3e-4)

loss_fn=torch.nn.BCEWithLogitsLoss()

num_epochs = 20
best_metric = 0

for epoch in range(num_epochs):
    for image, label in train_dataloader:
        image, label = image.to(device), label.to(device)
        
        prediction = pc_model(image)
        label = label.squeeze(1).squeeze(1)
        loss = loss_fn(prediction, label.float())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    with torch.no_grad():
        rolling_loss=0
        all_predictions=[]
        all_labels=[]
        for image, label in valid_dataloader:
            image, label = image.to(device), label.to(device)
            label = label.squeeze(1).squeeze(1)
            
            predictions = pc_model(image)
            
            all_predictions.append(predictions.detach().cpu().numpy())
            all_labels.append(label.detach().cpu().numpy())
        
        valid_predictions = np.concatenate(all_predictions)
        valid_labels = np.concatenate(all_labels)
        
        metric = roc_auc_score(valid_labels, valid_predictions)
        print(metric)
        
        if metric > best_metric:
            best_metric = metric
            torch.save(pc_model.state_dict(), f'../models/patch_cam_es.pt')
            
    torch.save(pc_model.state_dict(), f'../models/patch_cam_final.pt')