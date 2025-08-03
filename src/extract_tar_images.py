import tarfile
import os
from tqdm import tqdm

wanted_list = [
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

prefix = '/tmp/m271367/sherman_radisky'
image_dir = f'{prefix}/24-006496 - ML ACS/Participant Images/'

tar_files = [i for i in os.listdir(image_dir) if i.endswith('.tar')]

for tar_file in tqdm(tar_files):
    tar_file_path = os.path.join(image_dir, tar_file)
    try:
        with tarfile.open(tar_file_path, 'r') as tar:
            for member in tar.getmembers():
                if any(wanted_id in member.name for wanted_id in wanted_list):
                    print(f"Extracting {member.name}",flush=True)
                    try:
                        tar.extract(member, path=image_dir)
                    except Exception as e:
                        print(f"Failed to extract {member.name}: {e}",flush=True)
    except Exception as e:
        print(f"Failed to open {tar_file_path}: {e}",flush=True)
