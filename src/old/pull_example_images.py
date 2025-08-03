import numpy as np

import tifffile
import tarfile
import io
import os

from PIL import Image
from tqdm import tqdm

import pandas as pd
import cv2

slide_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Participant Images/'


def load_wsi(file_path,level=3):
    all_widths = []
    with tifffile.TiffFile(file_path) as tif:
        for page in tif.pages:
            all_widths.append(page.tags['ImageWidth'].value)
        level_2_idx = np.where([np.round(max(all_widths)/i)==4**(level-1) for i in all_widths])[0][0]
        image = tif.pages[level_2_idx].asarray()
    return image

    
pull_list = [
    '064834-B16',
    '009092-B43',
    '078415-B09',
    '037559-B01',
    '937487-B12',
    '934410-B09',
    '986666-B43',
    '007650-B09',
    '876951-B12',
    '928396-B06',
    '972670-B06',
    '017588-B11',
    '002123-B06',
    '029055-B04',
    '998409-B33',
]

pull_list = [
    '012842-B06',
    '992839-B02',
    '945024-B01',
    '981399-B06',
    '059150-B05',
]



tar_files = [i for i in os.listdir(slide_dir) if '.tar' in i]

if __name__ == '__main__':
    for tar_file in tqdm(tar_files):
        tar_file_path = f'{slide_dir}/{tar_file}'
        with tarfile.open(tar_file_path, 'r') as tar:
            for member in tar.getmembers():
                
                ndpi_file_name = member.name
                
                save_name = ndpi_file_name.split(' - ')[0]
                
                if any([i in ndpi_file_name for i in pull_list]):

                    file_obj = tar.extractfile(ndpi_file_name)
                    tiff_data = io.BytesIO(file_obj.read())

                    try:
                        full_image = load_wsi(tiff_data)
                    except:
                        print(f'Could not load images for {ndpi_file_name}')
                        continue
                        
                    full_image = Image.fromarray(full_image)
                    full_image.save(f'../results/example_images/{save_name}.png','PNG')
                    print(f'Saved image for {save_name}',flush=True)
