import torch.nn.functional as F
import torchvision
import torch

import albumentations as A
from albumentations.pytorch import ToTensorV2


class args:
    image_size = 512
    model_path = '../models/deeplab_mobilenet_segmentation_rrc_acs_full'
    low_res_path = '../models/low_res_segmentation_resnet_focal_full'
    low_res_2_path = '../models/low_res_segmentation_resnet_focal_2_full'
    level_3_path = '../models/level_3_segmentation_resnet_focal_es'
    
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

target_dict = {
    1:'cancer'
}

n_targets = len(target_dict)

val_transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])

"""
model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights='DEFAULT')
model.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))

model.load_state_dict(
    torch.load(
        args.model_path,
        map_location=device
    )
)

model.eval()

model.to(device)
"""

low_res_model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights='DEFAULT')
low_res_model = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
low_res_model.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))

low_res_model.load_state_dict(
    torch.load(
        args.low_res_path,
        map_location=device
    )
)

low_res_model.eval()

low_res_model.to(device)

low_res_model_2 = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights='DEFAULT')
low_res_model_2 = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
low_res_model_2.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))

low_res_model_2.load_state_dict(
    torch.load(
        args.low_res_2_path,
        map_location=device
    )
)

low_res_model_2.eval()

low_res_model_2.to(device)


"""
level_3_model = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
level_3_model.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))

level_3_model.load_state_dict(
    torch.load(
        args.level_3_path,
        map_location=device
    )
)

level_3_model.eval()

level_3_model.to(device)
"""

def segment_cancer(image):
    if image.shape[:2] != (args.image_size, args.image_size):
        raise ValueError(f"Input image must be 1024x1024, but got {image.shape[:2]}")
    
    model_input = val_transform(image=image)['image']

    logits = model(model_input.unsqueeze(0).to(device))['out']

    output = F.sigmoid(logits)[0][0].cpu().detach().numpy()

    return output

def segment_cancer_low_res(image):
    if image.shape[:2] != (args.image_size, args.image_size):
        raise ValueError(f"Input image must be 1024x1024, but got {image.shape[:2]}")
    
    model_input = val_transform(image=image)['image']

    logits = low_res_model(model_input.unsqueeze(0).to(device))['out']

    output = F.sigmoid(logits)[0][0].cpu().detach().numpy()

    return output

def segment_cancer_low_res_2(image):
    if image.shape[:2] != (args.image_size, args.image_size):
        raise ValueError(f"Input image must be 1024x1024, but got {image.shape[:2]}")
    
    model_input = val_transform(image=image)['image']

    logits = low_res_model_2(model_input.unsqueeze(0).to(device))['out']

    output = F.sigmoid(logits)[0][0].cpu().detach().numpy()

    return output

def segment_cancer_low_res_3(image):
    if image.shape[:2] != (args.image_size, args.image_size):
        raise ValueError(f"Input image must be 1024x1024, but got {image.shape[:2]}")
    
    model_input = val_transform(image=image)['image']

    logits = low_res_model_3(model_input.unsqueeze(0).to(device))['out']

    output = F.sigmoid(logits)[0].cpu().detach().numpy()

    return output
    
def segment_cancer_level_3(image):
    if image.shape[:2] != (512, 512):
        raise ValueError(f"Input image must be 512x512, but got {image.shape[:2]}")
    
    model_input = val_transform(image=image)['image']

    logits = low_res_model(model_input.unsqueeze(0).to(device))['out']

    output = F.sigmoid(logits)[0][0].cpu().detach().numpy()

    return output

