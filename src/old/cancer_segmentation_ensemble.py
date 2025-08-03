import torch.nn.functional as F
import torchvision
import torch

import numpy as np

import albumentations as A
from albumentations.pytorch import ToTensorV2


class args:
    image_size = 1024
    model_path = '../models/deeplab_mobilenet_segmentation_rrc_acs'
    
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

target_dict = {
    1:'cancer'
}

n_targets = len(target_dict)

val_transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

model_list = []

for i in range(5):

    model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights='DEFAULT')
    model.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))

    model.load_state_dict(
        torch.load(
            f'{args.model_path}_{i}_es',
            map_location=device
        )
    )

    model.eval()

    model.to(device)
    
    model_list.append(model)


def segment_cancer(image):
    if image.shape[:2] != (args.image_size, args.image_size):
        raise ValueError(f"Input image must be 1024x1024, but got {image.shape[:2]}")
    
    model_input = val_transform(image=image)['image']

    output = np.zeros((args.image_size,args.image_size))
    
    for i in range(5):
        logits = model_list[i](model_input.unsqueeze(0).to(device))['out']

        output += F.sigmoid(logits)[0][0].cpu().detach().numpy()
        
    output = output/5

    return output

