import numpy as np
import torch.nn as nn
import torch
from scipy.ndimage import center_of_mass
from PIL import Image
"""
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
"""
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

from cellSAM import segment_cellular_image

"""
cellSAM = get_model().eval()

cellSAM.to(device)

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
        img = img.to(device)

    preds = model.predict(img, x=None, boxes_per_heatmap=bounding_boxes, device=device, fast=fast)
    if preds is None:
        warn("No cells detected in the image.")
        return np.zeros(img.shape[1:], dtype=np.int32), None, None

    segmentation_predictions, _, x, bounding_boxes = preds

    print('segmentation predictions')
    print(np.unique(segmentation_predictions))
    if postprocess:
        segmentation_predictions = postprocess_predictions(segmentation_predictions)

    try:
        mask = fill_holes_and_remove_small_masks(segmentation_predictions, min_size=25)
    except:
        mask = np.zeros((512,512),dtype=np.uint8)
        print('error removing holes')
        
    if remove_boundaries:
        mask = subtract_boundaries(mask)

    return mask
"""

"""
def get_cancer_cells(img, mask, threshold=.5):
    out_dict = {}
    for i in range(2):
        for j in range(2):
            x = 512*i
            y = 512*j
            cell_img = Image.fromarray(img[x:x+512,y:y+512])
            cell_img = np.array(cell_img.resize((1024,1024)))
            cell_mask = segment_cell(img=cell_img, model=cellSAM, device='cuda')
            if len(np.unique(cell_mask))==1:
                continue
            cell_mask = cell_mask[::2,::2]
            cancer_cell_mask = (mask[x:x+512,y:y+512]>threshold)*cell_mask
            centroids = center_of_mass(
                cancer_cell_mask, 
                cancer_cell_mask, 
                np.unique(cancer_cell_mask)[1:]
            )
            out_dict[f'{x}_{y}']=centroids
    return out_dict
"""

def get_cancer_cell_density(img, mask, n_cells, area, threshold=.5):
    #np.save('../data/full_image.npy',img)
    cell_img = Image.fromarray(img)
    cell_img = np.array(cell_img.resize((1024,1024)))
    #cell_mask = segment_cell(img=cell_img, model=cellSAM, device='cuda')
    #np.save(f'../data/test_{x}_{y}.npy',cell_img)
    for i in range(2):
        for j in range(2):
            try:
                sub_cell_img = np.array(Image.fromarray(cell_img[i*512:(i+1)*512,j*512:(j+1)*512]).resize((1024,1024)))
                cell_mask, _, _ = segment_cellular_image(sub_cell_img, device='cuda')
                cell_mask = cell_mask[::4,::4]
                sub_mask = mask[i*256:(i+1*256),j*256:(j+1*256)]
                cancer_cell_mask = (sub_mask>threshold)*cell_mask
                n_cells += int(len(np.unique(cancer_cell_mask))-1)
                area += int(np.sum((sub_mask>threshold)))
            except Exception as e:
                print(e)
                continue
    return n_cells, area
            