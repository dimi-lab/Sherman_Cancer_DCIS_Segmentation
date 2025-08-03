import numpy as np
from cellSAM import segment_cellular_image

import torchvision
import cv2
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import os

class args:
    image_size = 1024

val_transform = A.Compose([
    A.PadIfNeeded(args.image_size, args.image_size, border_mode=cv2.BORDER_CONSTANT, value=0, always_apply=True),
    A.CenterCrop(args.image_size, args.image_size, p=1),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])


model = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
model.classifier[4] = torch.nn.Conv2d(256, 1, kernel_size=(1, 1), stride=(1, 1))

model.load_state_dict(
    torch.load(
        '../models/low_res_segmentation_resnet_focal_full',
        map_location='cpu'
    )
)

model.eval()


img_list = [i for i in os.listdir('../data/') if 'ndpi_patch' in i]

for img_name in img_list:
    print(img_name)
    img = np.load(f"../data/{img_name}")

    #input_image = val_transform(image = img)['image']

    #o = model(input_image.unsqueeze(0))

    #cell_img = Image.fromarray(img[:512,:512])
    #cell_img = np.array(cell_img.resize((1024,1024)))
    
    cell_img = np.array(Image.fromarray(img).resize((1024,1024)))
    for i in range(2):
        for j in range(2):
            try:
                cell_img_sub = np.array(Image.fromarray(cell_img[i*512:(i+1)*512,j*512:(j+1)*512]).resize((1024,1024)))
                np.save(f'../data/{img_name}_{i}_{j}.npy',cell_img_sub)
                mask, _, _ = segment_cellular_image(cell_img_sub, device='cuda')
                np.save(f"../data/{img_name}_cell_seg_mask_{i}_{j}.npy",mask)
            except:
                continue

    #ai_mask = F.sigmoid(o['out'].detach())[0][0]
    #np.save("../data/ai_mask.npy",ai_mask)