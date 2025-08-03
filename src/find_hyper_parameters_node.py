import pandas as pd
import numpy as np

from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from sklearn.model_selection import StratifiedKFold

import os

import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
Image.MAX_IMAGE_PIXELS = None

results_df = pd.read_csv('../results/density_scores.csv')

local = False

cps2_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Data/mayo_ml_brca_cps2.csv'
cps3_dir = '/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Data/mayo_ml_brca_cps3.csv'

if local:
    cps2_dir = cps2_dir.replace('/tmp/m271367/sherman_radisky/','T:/')
    cps3_dir = cps3_dir.replace('/tmp/m271367/sherman_radisky/','T:/')

cps2 = pd.read_csv(cps2_dir)
cps3 = pd.read_csv(cps3_dir)
cps2['study'] = 'cps2'
cps3['study'] = 'cps3'

all_cps = cps2 #pd.concat([cps2,cps3])
all_cps = all_cps.drop_duplicates('CURRENT_LABEL').reset_index(drop=True)

all_cps.study.value_counts()

results_df = results_df.merge(
    all_cps,
    how='inner',
    left_on='uid',
    right_on='CURRENT_LABEL'
)

size_df = pd.read_csv('../results/threshold_areas.csv')
results_df = size_df.merge(results_df).reset_index(drop=True)


results_df = results_df[results_df['ncode'].isin(['N0','N1','N2','N3'])].reset_index(drop=True)

label_dict = {
    'N0':0,
    'N1':1,
    'N2':2,
    'N3':3
}

results_df['label'] = [label_dict[i] for i in results_df['ncode']]

all_results = []

temp_df = results_df[(results_df.threshold==.4)&(results_df.window_size==64)].reset_index(drop=True)
    
for max_depth in range(6,10):
    all_acc = []
    all_f1 = []

    for i in tqdm(range(50)):
        skf = StratifiedKFold(n_splits=5,shuffle=True)

        for i, (train_index, test_index) in enumerate(skf.split(temp_df, temp_df['label'])):

            estimator = RandomForestClassifier(
                max_depth = max_depth,
                class_weight = 'balanced'
            ).fit(temp_df.loc[train_index,['size1']], temp_df.loc[train_index,'label'])

            acc = accuracy_score(
                temp_df.loc[test_index,'label'], 
                estimator.predict(temp_df.loc[test_index,['size1']])
            )

            f1 = f1_score(
                temp_df.loc[test_index,'label'], 
                estimator.predict(temp_df.loc[test_index,['size1']]),
                average='macro'
            )

            all_acc.append(acc)
            all_f1.append(f1)

    all_results.append({
        'max_depth':max_depth,
        'mean_acc':np.mean(all_acc),
        'mean_f1':np.mean(all_f1),
    })

    print(max_depth)
    print(np.mean(all_acc))
    print(np.mean(all_f1))

pd.DataFrame(all_results).to_csv('../results/size_only_max_depth_node.csv')




all_results = []

for threshold in [2,3,4,5,6,7,8]:
    x_col = f'threshold_0.{threshold}'
    for max_depth in range(6,10):
        all_acc = []
        all_f1 = []

        for i in tqdm(range(50)):
            skf = StratifiedKFold(n_splits=5,shuffle=True)
            
            for i, (train_index, test_index) in enumerate(skf.split(temp_df, temp_df['label'])):

                estimator = RandomForestClassifier(
                    max_depth = max_depth,
                    class_weight = 'balanced'
                ).fit(temp_df.loc[train_index,['size1',x_col]], temp_df.loc[train_index,'label'])

                acc = accuracy_score(
                    temp_df.loc[test_index,'label'], 
                    estimator.predict(temp_df.loc[test_index,['size1',x_col]])
                )

                f1 = f1_score(
                    temp_df.loc[test_index,'label'], 
                    estimator.predict(temp_df.loc[test_index,['size1',x_col]]),
                    average='macro'
                )

                all_acc.append(acc)
                all_f1.append(f1)

        all_results.append({
            'threshold':threshold/10,
            'max_depth':max_depth,
            'mean_acc':np.mean(all_acc),
            'mean_f1':np.mean(all_f1),
        })
        print(threshold)
        print(max_depth)
        print(np.mean(all_acc))
        print(np.mean(all_f1))

pd.DataFrame(all_results).to_csv('../results/thresholds_max_depth_node.csv')



all_results = []

x_cols = [f'threshold_0.{i}' for i in [2,3,4,5,6,7,8]]

x_cols.append('size1')
for max_depth in range(6,10):
    all_acc = []
    all_f1 = []

    for i in tqdm(range(50)):
        skf = StratifiedKFold(n_splits=5,shuffle=True)
        
        for i, (train_index, test_index) in enumerate(skf.split(temp_df, temp_df['label'])):

            estimator = RandomForestClassifier(
                max_depth = max_depth,
                class_weight = 'balanced'
            ).fit(temp_df.loc[train_index,x_cols], temp_df.loc[train_index,'label'])

            acc = accuracy_score(
                temp_df.loc[test_index,'label'], 
                estimator.predict(temp_df.loc[test_index,x_cols])
            )

            f1 = f1_score(
                temp_df.loc[test_index,'label'], 
                estimator.predict(temp_df.loc[test_index,x_cols]),
                average='macro'
            )

            all_acc.append(acc)
            all_f1.append(f1)

    all_results.append({
        'max_depth':max_depth,
        'mean_acc':np.mean(all_acc),
        'mean_f1':np.mean(all_f1),
    })

    print(max_depth)
    print(np.mean(all_acc))
    print(np.mean(all_f1))

pd.DataFrame(all_results).to_csv('../results/all_thresholds_max_depth_node.csv')






x_col = 'density_score'

all_results = []

for threshold in results_df.threshold.unique():
    for window_size in results_df.window_size.unique():
        for max_depth in range(6,10):
            temp_df = results_df[(results_df.threshold==threshold)&(results_df.window_size==window_size)].reset_index(drop=True)
            
            all_acc = []
            all_f1 = []

            for i in tqdm(range(50)):
                skf = StratifiedKFold(n_splits=5,shuffle=True)
                
                for i, (train_index, test_index) in enumerate(skf.split(temp_df, temp_df['label'])):

                    estimator = RandomForestClassifier(
                        max_depth = max_depth,
                        class_weight = 'balanced'
                    ).fit(temp_df.loc[train_index,['size1',x_col]], temp_df.loc[train_index,'label'])

                    acc = accuracy_score(
                        temp_df.loc[test_index,'label'], 
                        estimator.predict(temp_df.loc[test_index,['size1',x_col]])
                    )

                    f1 = f1_score(
                        temp_df.loc[test_index,'label'], 
                        estimator.predict(temp_df.loc[test_index,['size1',x_col]]),
                        average='macro'
                    )

                    all_acc.append(acc)
                    all_f1.append(f1)

            all_results.append({
                'window_size':window_size,
                'threshold':threshold,
                'max_depth':max_depth,
                'mean_acc':np.mean(all_acc),
                'mean_f1':np.mean(all_f1),
            })

            print(np.mean(all_acc))
            print(np.mean(all_f1))


            print(window_size)
            print(threshold)
            print(max_depth)

pd.DataFrame(all_results).to_csv('../results/density_scores_max_depth_node.csv')
