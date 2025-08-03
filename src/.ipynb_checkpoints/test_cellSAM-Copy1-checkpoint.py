import numpy as np
import torch.nn as nn

from cellSAM.sam_inference import CellSAM
from cellSAM.utils import (
    format_image_shape,
    normalize_image,
    fill_holes_and_remove_small_masks,
    subtract_boundaries,
)
from cellSAM.model import (
    get_model,
    postprocess_predictions,
    fill_holes_and_remove_small_masks
)

import torchvision
import cv2
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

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

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

cellSAM = get_model().eval()

def segment_cell(
    img: np.ndarray,
    model: nn.Module = None,
    normalize: bool = False,
    postprocess: bool = False,
    remove_boundaries: bool = False,
    bounding_boxes: list[list[float]] = None,
    bbox_threshold: float = 0.4,
    fast: bool = False,
    device: str = "cpu",
):
    model.bbox_threshold = bbox_threshold

    img = format_image_shape(img)
    if normalize:
        img = normalize_image(img)
    img = img.transpose((2, 0, 1))  # channel first for pytorch.
    img = torch.from_numpy(img).float().unsqueeze(0)

    if "cuda" in device:
        model, img = model.to(device), img.to(device)

    preds = model.predict(img, x=None, boxes_per_heatmap=bounding_boxes, device=device, fast=fast)
    if preds is None:
        warn("No cells detected in the image.")
        return np.zeros(img.shape[1:], dtype=np.int32), None, None

    segmentation_predictions, _, x, bounding_boxes = preds

    if postprocess:
        segmentation_predictions = postprocess_predictions(segmentation_predictions)

    mask = fill_holes_and_remove_small_masks(segmentation_predictions, min_size=25)
    if remove_boundaries:
        mask = subtract_boundaries(mask)

    return mask, x.cpu().numpy(), bounding_boxes


img = np.load("../data/level_2/images/low_res_patch_929836-B06 - 2020-11-20 19_0.npy")

print(img.shape)
input_image = val_transform(image = img)['image']

o = model(input_image.unsqueeze(0))

cell_img = Image.fromarray(img[:512,:512])
cell_img = np.array(cell_img.resize((1024,1024)))

mask, _, _ = segment_cell(img=cell_img, model=cellSAM, device='cuda')
np.save("../data/cell_seg_mask.npy",mask)

ai_mask = F.sigmoid(o['out'].detach())[0][0]
np.save("../data/ai_mask.npy",ai_mask)