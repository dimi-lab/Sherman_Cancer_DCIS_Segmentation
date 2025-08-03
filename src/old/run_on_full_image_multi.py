import numpy as np

import tifffile

import json

from skimage.color import rgb2gray
from skimage.filters import threshold_otsu

from cancer_segmentation_ensemble import segment_cancer
from cell_segmentation import segment_cells

from tqdm import tqdm

import pandas as pd

import xml.etree.ElementTree as ET
from skimage import measure

import os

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

            for i,(x,y) in enumerate(coords[::16]): 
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
    tile_size = 1024
    cancer_threshold = .5
    file_locations = '../data/test_wsi.csv'
    save_path = '../data/test_wsi.json'


def load_wsi(file_path):
    with tifffile.TiffFile(file_path) as tif:
        full_image = tif.pages[0].asarray()

    return full_image

def find_tissue(full_image):
    gray = rgb2gray(full_image[::args.tile_size,::args.tile_size])
        
    threshold = threshold_otsu(gray)
        
    mask = gray < threshold

    tissue_locations = np.where(mask)

    n_locations = len(tissue_locations[0])

    return tissue_locations, n_locations

def segment_cancer_cells(tile, threshold = args.cancer_threshold):
    cancer_probabilities = segment_cancer(tile)
    cancer_mask = (cancer_probabilities > threshold)

    """
    if np.sum(cancer_mask)>0:
        cell_mask = segment_cells(tile)
        cancer_cell_mask = cell_mask*cancer_mask
    else:
        cancer_cell_mask = cancer_mask
    """

    cancer_cell_mask = cancer_mask

    return cancer_cell_mask


def calculate_total_cancer_cells(file_path):
    full_image = load_wsi(file_path)
    tissue_locations, n_locations = find_tissue(full_image)

    total_cancer_cells = 0

    all_contours = []

    for i in tqdm(range(n_locations)):
        x = tissue_locations[0][i]*args.tile_size
        y = tissue_locations[1][i]*args.tile_size

        tile = full_image[x:x+args.tile_size,y:y+args.tile_size,:]

        if (len(tile)==0)|(tile.shape[0]!=1024)|(tile.shape[1]!=1024):
            continue

        cancer_cell_mask = segment_cancer_cells(tile)

        #total_cancer_cells += len(np.unique(cancer_cell_mask))
        total_cancer_cells += np.mean(cancer_cell_mask)

        contours = measure.find_contours(cancer_cell_mask, 0.5)

        contours = [np.array([x,y])+c for c in contours]

        all_contours.extend(contours)

    return total_cancer_cells, all_contours

target_dict = {
    1:'cancer'
}

if __name__ == '__main__':
    file_locations = pd.read_csv(args.file_locations)

    output = {}

    for file_path in file_locations['file_path']:
        try:
            cell_counts, all_contours = calculate_total_cancer_cells(file_path)
        except Exception as e:
            print(e)
            print(f'Could not process {file_path}')
        output[file_path] = cell_counts

        xml_tree,_ = replace_mask(
            '../data/blank_tracing.xml',
            [all_contours],
            304977,
            134012034,
            target_dict,
        )

        save_name = file_path.split('/')[-1].split(' - ')[0]
        
        save_path=f'../data/ai_predictions/{save_name}.xml'
        xml_tree.write(save_path, encoding="utf-8", xml_declaration=True)

        with open(args.save_path, 'w') as f:
            json.dump(output, f)
