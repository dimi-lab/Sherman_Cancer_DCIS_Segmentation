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

train_df = pd.read_csv('../data/train_context_df.csv')
test_df = pd.read_csv('../data/test_context_df.csv')


from torchvision.models.segmentation.deeplabv3 import MobileNetV3, FCNHead, DeepLabHead, DeepLabV3
from torchvision.models._utils import IntermediateLayerGetter

from torchvision.models import mobilenet_v3_large

from torch import nn, Tensor
from collections import OrderedDict
from typing import Dict, Optional

import torch.nn.functional as F

class _ContextSegmentationModel(nn.Module):
    __constants__ = ["aux_classifier"]

    def __init__(self, backbone: nn.Module, classifier: nn.Module, aux_classifier: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.classifier = classifier
        self.aux_classifier = aux_classifier

    def forward(self, x: Tensor, context_embedding: Tensor) -> Dict[str, Tensor]:
        input_shape = x.shape[-2:]
        # contract: features is a dict of tensors
        features = self.backbone(x)

        result = OrderedDict()
        x = features["out"]
        batch_size = x.shape[0]
        embedding_dim = context_embedding.shape[1]
        context_embedding = context_embedding.view(batch_size, embedding_dim, 1, 1)
        context_embedding = context_embedding.expand(-1, -1, x.shape[-2], x.shape[-1])
        
        x = torch.cat((x, context_embedding), dim=1)
        x = self.classifier(x)
        x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)
        result["out"] = x

        if self.aux_classifier is not None:
            x = features["aux"]
            x = self.aux_classifier(x)
            x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)
            result["aux"] = x

        return result
    

class DeepLabV3Context(_ContextSegmentationModel):
    """
    Implements DeepLabV3 model from
    `"Rethinking Atrous Convolution for Semantic Image Segmentation"
    <https://arxiv.org/abs/1706.05587>`_.

    Args:
        backbone (nn.Module): the network used to compute the features for the model.
            The backbone should return an OrderedDict[Tensor], with the key being
            "out" for the last feature map used, and "aux" if an auxiliary classifier
            is used.
        classifier (nn.Module): module that takes the "out" element returned from
            the backbone and returns a dense prediction.
        aux_classifier (nn.Module, optional): auxiliary classifier used during training
    """

    pass

backbone = mobilenet_v3_large(weights="DEFAULT")

aux = False
num_classes = 1
embedding_dim = 768

backbone = backbone.features
# Gather the indices of blocks which are strided. These are the locations of C1, ..., Cn-1 blocks.
# The first and last blocks are always included because they are the C0 (conv1) and Cn.
stage_indices = [0] + [i for i, b in enumerate(backbone) if getattr(b, "_is_cn", False)] + [len(backbone) - 1]
out_pos = stage_indices[-1]  # use C5 which has output_stride = 16
out_inplanes = backbone[out_pos].out_channels
aux_pos = stage_indices[-4]  # use C2 here which has output_stride = 8
aux_inplanes = backbone[aux_pos].out_channels
return_layers = {str(out_pos): "out"}
if aux:
    return_layers[str(aux_pos)] = "aux"
backbone = IntermediateLayerGetter(backbone, return_layers=return_layers)

out_inplanes = embedding_dim + out_inplanes

aux_classifier = FCNHead(aux_inplanes, num_classes) if aux else None
classifier = DeepLabHead(out_inplanes, num_classes)
model = DeepLabV3Context(backbone, classifier, aux_classifier)

class args:
    image_size = 1024
    learning_rate = 3e-4
    n_epochs = 500
    batch_size = 4
    main_dir = '../data/'
    save_path = '../models/deeplab_mobilenet_segmentation_rrc_acs_context'
    
if 'full' in args.save_path:
    train_df = pd.concat([train_df,test_df]).reset_index(drop=True)
    
target_dict = {
    1:'invasive_cancer'
}

train_transform = A.Compose([
    A.PadIfNeeded(args.image_size, args.image_size, 
                  border_mode=cv2.BORDER_CONSTANT, value=0, 
                  position='random',
                  always_apply=True),
    A.RandomCrop(args.image_size, args.image_size, p=1),
    A.Rotate([-90,90],border_mode=cv2.BORDER_CONSTANT,value=0.),
    A.RandomResizedCrop(
        args.image_size, args.image_size,
        scale=(.9,1.1),
        ratio=(.9,1.1),
        p=1),
    A.VerticalFlip(p=0.5),  
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Blur(p=.1),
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
        blob_name = f"{self.main_dir}/images/{img_name}"
        img = np.array(np.load(blob_name),dtype=np.uint8)

        blob_name = blob_name.replace('images','masks')
        masks = [np.load(blob_name)]
        
        blob_name = blob_name.split('_')[0]+'.npy'
        blob_name = blob_name.replace('masks','full_embeddings')
        context = np.load(blob_name)
            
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

        return img, masks, context
    
train_dataset = CancerSegDataset(train_df,args.main_dir,target_dict,transform=train_transform)
test_dataset = CancerSegDataset(test_df,args.main_dir,target_dict, transform=val_transform)

data_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,)

data_loader_test = torch.utils.data.DataLoader(
    test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,)
    #collate_fn=utils.collate_fn)
    
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

n_targets = len(target_dict)

"""
model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights='DEFAULT')

if 'resnet' in args.save_path:
    model = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
    
model.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))
"""

loss_fn=torch.nn.CrossEntropyLoss()
loss_fn=torch.nn.BCEWithLogitsLoss()#pos_weight=torch.tensor([2]).to(device))



params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=args.learning_rate)

model.to(device)

print('model ready')

def train_one_epoch(epoch_index):
    running_loss = 0.
    last_loss = 0.

    for i, data in enumerate(data_loader):

        inputs, labels, context = data
        
        inputs=inputs.to(device)
        labels=labels.to(device)
        context=context.to(device)
        
        optimizer.zero_grad()

        outputs = model(inputs, context)
        
        loss = loss_fn(outputs['out'], labels.to(device).float())

        loss.backward()

        optimizer.step()

        print('  batch {} loss: {}             '.format(i + 1, loss.item()),end='\r')
        break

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
                inputs, labels, context = vdata
                inputs=inputs.to(device)
                labels=labels.to(device)
                context=context.to(device)
                
                outputs = model(inputs, context)

                loss = loss_fn(outputs['out'], labels.to(device).float())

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