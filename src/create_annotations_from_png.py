
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from scipy.ndimage import maximum_filter
import imageio.v3 as iio  

from PIL import Image
Image.MAX_IMAGE_PIXELS = None

import xml.etree.ElementTree as ET
from skimage import measure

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


def dilate_positive_regions(binary_mask, window_size=64):
    footprint = np.ones((window_size, window_size), dtype=bool)
    dilated_mask = maximum_filter(binary_mask.astype(bool), footprint=footprint)
    return dilated_mask.astype(np.uint8)

probability_map_dir = '../results/probability_maps/' 
output_dir = '../results/'
threshold = .4
window_size = 64

target_dict = {
    1:'cancer'
}


probability_map_list = [i for i in os.listdir(probability_map_dir) if '.png' in i]
uid_list = list(set([i.split('_')[0] for i in probability_map_list if i.endswith('.png')]))

to_create_list = [
    '992839-B02',
    '057544-B03',
    '992146-B03',
    '982012-B04',
    '036182-B03',
    '060076-B11',
    '063749-B01',
    '037170-B04',
    '853491-B05',
    '928251-B10',
    '977148-B09',
    '800592-B05'
]


for uid in tqdm(uid_list):
    uid_prob_map_list = [i for i in probability_map_list if uid in i and i.endswith('.png')]

    uid_in_list = any([i in uid for i in to_create_list])
    if not uid_in_list:
        continue

    if len(uid_prob_map_list) != 2:
        print(f'Unable to process {uid} - expected 2 probability maps, found {len(uid_prob_map_list)}')
        continue

    try:
        level_0_map = iio.imread(f'{probability_map_dir}/{uid}_cancer_0.png') / 255.0
        level_1_map = iio.imread(f'{probability_map_dir}/{uid}_cancer_1.png') / 255.0
    except Exception as e:
        print(f"Error reading {uid}: {e}")
        continue

    final_map = level_0_map * 0.7 + level_1_map * 0.3

    binary_mask = (final_map > threshold).astype(np.uint8)

    contours = measure.find_contours(binary_mask, .5)

    contours = [np.array(c)*4 for c in contours]

    xml_tree,_ = replace_mask(
        '../data/blank_tracing.xml',
        [contours],
        304977,
        134012034,
        target_dict,
    )

    save_path=f'../results/ai_annotations/{uid}_{threshold}.xml'

    xml_tree.write(save_path, encoding="utf-8", xml_declaration=True)

    """
    binary_mask = (final_map > threshold).astype(np.uint8)

    dilated = dilate_positive_regions(binary_mask, window_size=window_size)
    density_score = 0.0 if dilated.sum() == 0 else binary_mask.sum() / dilated.sum()
    """


