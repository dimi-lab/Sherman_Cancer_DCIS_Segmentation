import torch.nn.functional as F
import torchvision
import torch

import albumentations as A
from albumentations.pytorch import ToTensorV2


class args:
    image_size = 520
    level_1_path = '../models/cancer_and_dcis_0_1_6e328b31-494c-4f25-b49e-972100296416'
    #level_2_path = '../models/cancer_and_dcis_0_2_8e01f045-1aa5-445e-b5a4-83b68fe9a50c'
    level_2_path = '../models/cancer_and_dcis_0_2_e929e37e-d1ed-45c8-a242-648ce8f72919'
    level_3_path = '../models/cancer_and_dcis_0_3_2512025e-ea40-490f-b593-d1f96fb008a7'
    #level_3_path = '../models/cancer_and_dcis_0_3_52866520-595a-4fa4-a86d-8e3d8aa6d90d'
    
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

target_dict = {
    1:'cancer',
    2:'dcis'
}

n_targets = len(target_dict)

val_transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2(transpose_mask=True)
])


model_1 = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
model_1.classifier[4] = torch.nn.Conv2d(256, n_targets, kernel_size=(1, 1), stride=(1, 1))

model_1.load_state_dict(
    torch.load(
        args.level_1_path,
        map_location=device
    )
)

model_1.eval()
model_1.to(device)




model_2 = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
model_2.classifier[4] = torch.nn.Conv2d(256, 1, kernel_size=(1, 1), stride=(1, 1))

model_2.load_state_dict(
    torch.load(
        args.level_2_path,
        map_location=device
    )
)

model_2.eval()
model_2.to(device)




model_3 = torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
model_3.classifier[4] = torch.nn.Conv2d(256, 1, kernel_size=(1, 1), stride=(1, 1))

model_3.load_state_dict(
    torch.load(
        args.level_3_path,
        map_location=device
    )
)

model_3.eval()
model_3.to(device)



def segment_cancer_level_1(image):
    model_input = val_transform(image=image)['image']

    logits = model_1(model_input.unsqueeze(0).to(device))['out']

    output = F.sigmoid(logits)[0].cpu().detach().numpy()

    return output


def segment_cancer_level_2(image):
    model_input = val_transform(image=image)['image']

    logits = model_2(model_input.unsqueeze(0).to(device))['out']

    output = F.sigmoid(logits)[0].cpu().detach().numpy()

    return output


def segment_cancer_level_3(image):
    model_input = val_transform(image=image)['image']

    logits = model_3(model_input.unsqueeze(0).to(device))['out']

    output = F.sigmoid(logits)[0].cpu().detach().numpy()

    return output
