import sys

import numpy as np

import tifffile
import tarfile
import io
import os

import json
import sys
from skimage.draw import polygon
from shapely import Polygon

from cancer_dcis_segmentation import segment_cancer_level_1, segment_cancer_level_2, segment_cancer_level_3
#from cell_segmentation import segment_cells

from PIL import Image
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
    tile_size = 520
    cancer_threshold = .5
    file_locations = '../data/test_wsi.csv'
    save_path = '../data/test_inference.json'
    slide_dir = '/home/peiliang/projects/Dr_Sherman/tar_file'


def load_wsi(file_path,level=2):
    all_widths = []
    with tifffile.TiffFile(file_path) as tif:
        for page in tif.pages:
            all_widths.append(page.tags['ImageWidth'].value)
        level_2_idx = np.where([np.round(max(all_widths)/i)==4**(level-1) for i in all_widths])[0][0]
        image = tif.pages[level_2_idx].asarray()
    return image

def prob_map_to_8bit(prob_map):
    """
    Convert a probability map (float32, 0-1) to 8-bit grayscale image (uint8, 0-255)
    """
    # Clip just in case
    prob_map = np.clip(prob_map, 0.0, 1.0)
    
    # Scale and convert to uint8
    gray_8bit = (prob_map * 255).astype(np.uint8)
    return gray_8bit
    
try:
    with open(args.save_path,'r') as f:
        output = json.load(f)
except:
    output = {}
    
# current_files = list(output.keys())
# current_files = [i.split(' - ')[0] for i in current_files]

# current_files = [i.split('_cancer')[0] for i in os.listdir('../results/probability_maps/')]

#cps2 = pd.read_csv('/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Data/mayo_ml_brca_cps2.csv')
cps3 = pd.read_csv('/home/peiliang/projects/Dr_Sherman/mayo_ml_brca_cps3.csv')

#all_cps = pd.concat([cps2,cps3])
all_cps = pd.concat([cps3])

#idx = (all_cps.tcode.isin(['T1','T2','T3']))&(~all_cps['size1'].isna())&(all_cps['size1']!=999.0)

idx = (all_cps.tcode.isin(['T1','T1a','T1b','T1c','T2','T3']))&(~all_cps['tumor_size'].isna())
all_cps = all_cps[idx].reset_index(drop=True)

#all_cps = all_cps[~all_cps['CURRENT_LABEL'].isin(current_files)].reset_index(drop=True)

pull_list = all_cps['CURRENT_LABEL'].tolist()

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

tar_files = [i for i in os.listdir(args.slide_dir) if '.tar' in i]

if __name__ == '__main__':
    for tar_file in tqdm(tar_files):
        tar_file_path = f'{args.slide_dir}/{tar_file}'
        with tarfile.open(tar_file_path, 'r') as tar:
            for member in tar.getmembers():
                
                ndpi_file_name = member.name
                
                save_name = ndpi_file_name.split(' - ')[0]
                print(f"ndpi_file_name:{ndpi_file_name}")
                print(f"save_name:{save_name}")
                
                # if save_name in current_files:
                #     print(f'already processed {save_name}',flush=True)
                #     continue
                
                if any([i in ndpi_file_name for i in pull_list]):
                    print(f"开始处理图片:{ndpi_file_name}")
                    file_obj = tar.extractfile(ndpi_file_name)
                    tiff_data = io.BytesIO(file_obj.read())

                    try:
                        full_image = load_wsi(tiff_data)
                    except:
                        print(f'Could not load images for {ndpi_file_name}')
                        continue
                            
                    height, width, channels = full_image.shape

                    # Create arrays to store probabilities and counts
                    probabilities = np.zeros((1,height, width), dtype=np.float32)
                    counts = np.zeros((height, width), dtype=np.float32)

                    #---------------------第一轮patch预测（高分辨率，原始level=2图像）------------------
                    #将完整图像按520x520的大小逐块取出
                    #每个patch调用函数segment_cancer_level_2预测癌症概率
                    #将每个patch的概率叠加到全局概率图probabilities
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

                    # Average probabilities 最终概率图
                    probabilities /= counts

                    #---------------------第二轮patch预测（低分辨率，进一步缩小4倍后的图像）------------------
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
                    #更粗尺度的癌症概率图
                    probabilities_2 = resized_probs

                    #将上面两次预测的概率图融合，赋予不同权重（70%高分辨率，30%低分辨率）
                    cancer_probabilities = .7*probabilities[0]+.3*probabilities_2[0]
                    #dcis_probabilities = .5*probabilities[1]+.5*probabilities_2[1]


                    #------------------------结果保存----------------
                    save_name = ndpi_file_name.split(' - ')[0]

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

                    temp_dict = {}
                

