import sys

import numpy as np

import tifffile
import tarfile
import io

import json


from cancer_segmentation import segment_cancer_low_res, segment_cancer_low_res_2
#from cell_segmentation import segment_cells

from tqdm import tqdm

import pandas as pd
import cv2

import xml.etree.ElementTree as ET
from skimage import measure, filters, color

def replace_mask(file_path,region_list,uid,annotation_id,target_dict):
    counter=0
    
    tree = ET.parse(file_path)
    root = tree.getroot()
    

    for region_coords in region_list:
        annotation_id=annotation_id+counter
        counter+=1
                    
        annotation=ET.SubElement(root,'Annotation')
        image_id=ET.SubElement(annotation,'ImageId')
        image_id.text=str(uid)
        regions=ET.SubElement(annotation,'Regions')
        annotation.set('Id',str(annotation_id))
    
        for j,coords in enumerate(region_coords):
            region=ET.SubElement(regions,'Region')
            region.set('DisplayId',str(int(counter)))
            region.set('NegativeROA',str(0))
            vertices=ET.SubElement(region,'Vertices')

            for i,(x,y) in enumerate(coords[::4]): 
                if i==0:
                    final_x=x
                    final_y=y
                vertex=ET.SubElement(vertices,'Vertex')
                vertex.set('X',str(int(y)))
                vertex.set('Y',str(int(x)))
                vertex.set('Z',str(int(0)))

                if i==len(coords):
                    vertex=ET.SubElement(vertices,'Vertex')
                    vertex.set('X',str(int(final_y)))
                    vertex.set('Y',str(int(final_x)))
                    vertex.set('Z',str(int(0)))

    return tree, annotation_id


class args:
    tile_size = 512
    cancer_threshold = .5
    file_locations = '../data/test_wsi.csv'
    save_path = '../data/test_wsi.json'


def load_wsi(file_path,level=2):
    all_widths = []
    with tifffile.TiffFile(file_path) as tif:
        for page in tif.pages:
            all_widths.append(page.tags['ImageWidth'].value)
        level_2_idx = np.where([np.round(max(all_widths)/i)==4**(level-1) for i in all_widths])[0][0]
        image = tif.pages[level_2_idx].asarray()
    return image

file_locations = pd.read_csv(args.file_locations)


target_dict = {
    1:'cancer'
}

threshold = .5

patch_size = 512
overlap = 256
step = patch_size - overlap

center_size = patch_size // 2 
weight_mask = np.ones((patch_size, patch_size), dtype=np.float32)

center_start = (patch_size - center_size) // 2
center_end = center_start + center_size

weight_mask[center_start:center_end, center_start:center_end] = 2.0


if __name__ == '__main__':
    tar_file_path = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Participant Images/images-2-cps3-part-004.tar'
    
    output_save_name = tar_file_path.split('/')[-1].split('.')[0]
    
    output = {}
    
    with tarfile.open(tar_file_path, 'r') as tar:
        image_list = []
        for member in tar.getmembers():
            image_list.append(member.name) 
            
        for image_name in image_list:
            file_obj = tar.extractfile(image_name)
            tiff_data = io.BytesIO(file_obj.read())

            try:
                full_image = load_wsi(tiff_data)
            except:
                print(f'Could not load images for {image_name}')
                continue
            
            # Image dimensions
            height, width, channels = full_image.shape

            # Create arrays to store probabilities and counts
            probabilities = np.zeros((height, width), dtype=np.float32)
            counts = np.zeros((height, width), dtype=np.float32)

            for y in tqdm(range(0, height-overlap, step)):
                for x in range(0, width-overlap, step):
                    patch = full_image[y:y+patch_size, x:x+patch_size, :]
                    patch_h, patch_w, _ = patch.shape

                    # If the patch is smaller than patch_size, pad it
                    if patch_h < patch_size or patch_w < patch_size:
                        padded_patch = np.zeros((patch_size, patch_size, channels), dtype=patch.dtype)
                        padded_patch[:patch_h, :patch_w, :] = patch
                        patch = padded_patch

                    patch_probs = segment_cancer_low_res(patch)
                    probabilities[y:y+patch_size, x:x+patch_size] += patch_probs[:patch_h, :patch_w]*weight_mask[:patch_h, :patch_w]
                    counts[y:y+patch_size, x:x+patch_size] += weight_mask[:patch_h, :patch_w]

            # Average probabilities
            probabilities /= counts
        
            full_image = cv2.resize(full_image, dsize=(int(width/2), int(height/2)), interpolation=cv2.INTER_CUBIC)
            probabilities_2 = np.zeros((int(height/2), int(width/2)), dtype=np.float32)
            counts_2 = np.zeros((int(height/2), int(width/2)), dtype=np.float32)

            for y in tqdm(range(0, int(height/2)-overlap, step)):
                for x in range(0, int(width/2)-overlap, step):
                    patch = full_image[y:y+patch_size, x:x+patch_size, :]
                    patch_h, patch_w, _ = patch.shape

                    # If the patch is smaller than patch_size, pad it
                    if patch_h < patch_size or patch_w < patch_size:
                        padded_patch = np.zeros((patch_size, patch_size, channels), dtype=patch.dtype)
                        padded_patch[:patch_h, :patch_w, :] = patch
                        patch = padded_patch

                    patch_probs = segment_cancer_low_res_2(patch)
                    probabilities_2[y:y+patch_size, x:x+patch_size] += patch_probs[:patch_h, :patch_w]*weight_mask[:patch_h, :patch_w]
                    counts_2[y:y+patch_size, x:x+patch_size] += weight_mask[:patch_h, :patch_w]

            # Average probabilities
            probabilities_2 /= counts_2

            probabilities_2 = cv2.resize(probabilities_2, dsize=(int(width), int(height)), interpolation=cv2.INTER_CUBIC)

            probabilities = (probabilities + probabilities_2)/2
            
            temp_dict = {}
            
            gray = color.rgb2gray(full_image)
            
            thresh = filters.threshold_otsu(gray)
            
            binary_mask = gray < thresh
            
            temp_dict['normalizing_constant'] = int(np.sum(binary_mask)*4)

            for p in [.7,.6,.5,.4,.3]:

                temp_dict[float(p)] = int(np.sum(probabilities>p))

            output[image_name] = temp_dict
            
            with open(f'../data/{output_save_name}.json','w') as f:
                json.dump(output,f)