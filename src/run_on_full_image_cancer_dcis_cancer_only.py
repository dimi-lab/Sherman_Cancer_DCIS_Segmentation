import sys
import os

import numpy as np

import tifffile

import json

from skimage.color import rgb2gray
from skimage.filters import threshold_otsu

from cancer_dcis_segmentation import segment_cancer_level_1, segment_cancer_level_2, segment_cancer_level_3

from tqdm import tqdm

import pandas as pd
import cv2

import xml.etree.ElementTree as ET
from skimage import measure

from PIL import Image

def prob_map_to_8bit(prob_map):
    prob_map = np.clip(prob_map, 0.0, 1.0)
    
    gray_8bit = (prob_map * 255).astype(np.uint8)
    return gray_8bit

def replace_mask(file_path,region_list,uid,annotation_id,target_dict):
    counter=0
    
    tree = ET.parse(file_path)
    root = tree.getroot()
    
    colors = [6734501,16551266]
    
    for color_index, region_coords in enumerate(region_list):
        color = colors[color_index]
        annotation_id=annotation_id+counter
        counter+=1
                    
        annotation=ET.SubElement(root,'Annotation')
        image_id=ET.SubElement(annotation,'ImageId')
        image_id.text=str(uid)
        regions=ET.SubElement(annotation,'Regions')
        annotation.set('Id',str(annotation_id))
        annotation.set('LineColor', str(color))
    
        for j,coords in enumerate(region_coords):
            region=ET.SubElement(regions,'Region')
            region.set('DisplayId',str(int(counter)))
            region.set('NegativeROA',str(0))
            vertices=ET.SubElement(region,'Vertices')

            for i,(x,y) in enumerate(coords[::16]): 
                if i==0:
                    final_x=x
                    final_y=y
                vertex=ET.SubElement(vertices,'Vertex')
                vertex.set('X',str(int(y)))
                vertex.set('Y',str(int(x)))
                vertex.set('Z',str(int(0)))

            vertex=ET.SubElement(vertices,'Vertex')
            vertex.set('X',str(int(final_y)))
            vertex.set('Y',str(int(final_x)))
            vertex.set('Z',str(int(0)))

    return tree, annotation_id


class args:
    tile_size = 520
    cancer_threshold = .5
    file_locations = '../data/test_wsi.csv'
    save_path = '../data/test_wsi.json'
    slide_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Participant Images/'

def load_wsi(file_path,level=2):
    all_widths = []
    with tifffile.TiffFile(file_path) as tif:
        for page in tif.pages:
            all_widths.append(page.tags['ImageWidth'].value)
        level_2_idx = np.where([np.round(max(all_widths)/i)==4**(level-1) for i in all_widths])[0][0]
        image = tif.pages[level_2_idx].asarray()
    return image

file_locations = pd.read_csv(args.file_locations)

file_locations = [f'{args.slide_dir}{i}' for i in os.listdir(args.slide_dir) if '.ndpi' in i]

print(len(file_locations),flush=True)

current_annotations = [i.split('_')[0] for i in os.listdir(args.slide_dir) if'.xml' in i]

current_names = [i.replace('.xml','.ndpi') for i in current_annotations]

file_locations = [i for i in file_locations if i.split('/')[-1] not in current_names]

print(len(file_locations),flush=True)

target_dict = {
    1:'cancer'
}

threshold = .5

patch_size = 520
overlap = 260
step = patch_size - overlap

center_size = patch_size // 2 
weight_mask = np.ones((patch_size, patch_size), dtype=np.float32)

center_start = (patch_size - center_size) // 2
center_end = center_start + center_size

weight_mask[center_start:center_end, center_start:center_end] = 2.0

if __name__ == '__main__':
    output = {}

    for file_path in file_locations:#['file_path']:
        if any([i in file_path for i in current_annotations]):
            continue
        try:
            full_image = load_wsi(file_path)
        except:
            print(f'Could not load images for {file_path}')
            continue
        
        # Image dimensions
        height, width, channels = full_image.shape

        # Create arrays to store probabilities and counts
        probabilities = np.zeros((1,height, width), dtype=np.float32)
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

                patch_probs = segment_cancer_level_2(patch)
                probabilities[:,y:y+patch_size, x:x+patch_size] += patch_probs[:,:patch_h, :patch_w]*weight_mask[:patch_h, :patch_w]
                counts[y:y+patch_size, x:x+patch_size] += weight_mask[:patch_h, :patch_w]

        # Average probabilities
        probabilities /= counts
        
        full_image = cv2.resize(full_image, dsize=(int(width/4), int(height/4)), interpolation=cv2.INTER_CUBIC)
        probabilities_2 = np.zeros((1, int(height/4), int(width/4)), dtype=np.float32)
        counts_2 = np.zeros((int(height/4), int(width/4)), dtype=np.float32)
        
        for y in tqdm(range(0, int(height/4)-overlap, step)):
            for x in range(0, int(width/4)-overlap, step):
                patch = full_image[y:y+patch_size, x:x+patch_size, :]
                patch_h, patch_w, _ = patch.shape

                # If the patch is smaller than patch_size, pad it
                if patch_h < patch_size or patch_w < patch_size:
                    padded_patch = np.zeros((patch_size, patch_size, channels), dtype=patch.dtype)
                    padded_patch[:patch_h, :patch_w, :] = patch
                    patch = padded_patch

                patch_probs = segment_cancer_level_3(patch)
                probabilities_2[:,y:y+patch_size, x:x+patch_size] += patch_probs[:,:patch_h, :patch_w]*weight_mask[:patch_h, :patch_w]
                counts_2[y:y+patch_size, x:x+patch_size] += weight_mask[:patch_h, :patch_w]

        # Average probabilities
        probabilities_2 /= counts_2
        
        
        resized_probs = np.zeros((1, height, width), dtype=np.float32)
        for i in range(1):
            resized_probs[i] = cv2.resize(probabilities_2[i], dsize=(width, height), interpolation=cv2.INTER_CUBIC)

        probabilities_2 = resized_probs
        """
        full_image = cv2.resize(full_image, dsize=(int(width/16), int(height/16)), interpolation=cv2.INTER_CUBIC)
        probabilities_3 = np.zeros((2,int(height/16), int(width/16)), dtype=np.float32)
        counts_3 = np.zeros((int(height/16), int(width/16)), dtype=np.float32)
        
        for y in tqdm(range(0, int(height/16)-overlap, step)):
            for x in range(0, int(width/16)-overlap, step):
                patch = full_image[y:y+patch_size, x:x+patch_size, :]
                patch_h, patch_w, _ = patch.shape

                # If the patch is smaller than patch_size, pad it
                if patch_h < patch_size or patch_w < patch_size:
                    padded_patch = np.zeros((patch_size, patch_size, channels), dtype=patch.dtype)
                    padded_patch[:patch_h, :patch_w, :] = patch
                    patch = padded_patch

                patch_probs = segment_cancer_level_3(patch)
                
                probabilities_3[:,y:y+patch_size, x:x+patch_size] += patch_probs[:,:patch_h, :patch_w]*weight_mask[:patch_h, :patch_w]
                counts_3[y:y+patch_size, x:x+patch_size] += weight_mask[:patch_h, :patch_w]

        # Average probabilities
        probabilities_3 /= counts_3
        
        resized_probs = np.zeros((2, height, width), dtype=np.float32)
        for i in range(2):
            resized_probs[i] = cv2.resize(probabilities_3[i], dsize=(width, height), interpolation=cv2.INTER_CUBIC)

        probabilities_3 = resized_probs
        """
        cancer_probabilities = .7*probabilities[0]+.3*probabilities_2[0]
        #dcis_probabilities = .5*probabilities[1]+.5*probabilities_2[1]
        
        save_name = file_path.split('/')[-1].split(' - ')[0]

        gray_8bit_0 = prob_map_to_8bit(probabilities[0])
        gray_8bit_1 = prob_map_to_8bit(probabilities_2[0])
    
        Image.fromarray(gray_8bit_0).save(
            f'../results/probability_maps/{save_name}_cancer_0.png'
            )

        Image.fromarray(gray_8bit_1).save(
            f'../results/probability_maps/{save_name}_cancer_1.png'
            )
        
        #np.save(f'../results/probability_maps/{save_name}_cancer_0.npy',probabilities[0])
        #np.save(f'../results/probability_maps/{save_name}_cancer_1.npy',probabilities_2[0])
        #np.save(f'../results/probability_maps/{save_name}_dcis.npy',dcis_probabilities)
        
        for p in [.3,.4,.5]:
            all_contours = []
            for i in [0]:#[0,1]:
                contours = measure.find_contours(probabilities[i], p)

                contours = [np.array(c)*4 for c in contours]
                
                all_contours.append(contours)

            xml_tree,_ = replace_mask(
                '../data/blank_tracing.xml',
                all_contours,
                304977,
                134012034,
                target_dict,
            )
            
            save_name = file_path.split('/')[-1].split(' - ')[0]

            save_path=f'../data/ai_predictions_cancer_only/{save_name}_{p}.xml'
            xml_tree.write(save_path, encoding="utf-8", xml_declaration=True)
            