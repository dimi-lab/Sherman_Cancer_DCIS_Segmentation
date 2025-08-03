import pandas as pd
import numpy as np

from tqdm import tqdm

from lifelines.utils import concordance_index
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored

from scipy.stats import spearmanr
from scipy.stats import ttest_rel

import random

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

all_cps = pd.concat([cps2,cps3])
all_cps = all_cps.drop_duplicates('CURRENT_LABEL').reset_index(drop=True)

all_cps.study.value_counts()

results_df = results_df.merge(
    all_cps,
    how='left',
    left_on='uid',
    right_on='CURRENT_LABEL'
)


size_df = pd.read_csv('../results/threshold_areas.csv')
results_df = size_df.merge(results_df).reset_index(drop=True)

results_df['event'] = results_df['primbrcadth']==1

results_df['time'] = results_df['overallmort_time'].fillna(results_df['overallmort_time'].max())


all_results = []

temp_df = results_df[(results_df.threshold==.4)&(results_df.window_size==64)].reset_index(drop=True)
    
for max_depth in range(2,6):
    all_scores = []

    for i in tqdm(range(100)):
        skf = StratifiedKFold(n_splits=5,shuffle=True)

        for i, (train_index, test_index) in enumerate(skf.split(temp_df, temp_df['event'])):

            survival_data_train = np.array([
                (row['event'], row['time']) for _, row in temp_df.loc[train_index,:].reset_index(drop=True).iterrows()
            ], dtype=[('event', 'bool'), ('time', 'float')])
            survival_data_test = np.array([
                (row['event'], row['time']) for _, row in temp_df.loc[test_index,:].reset_index(drop=True).iterrows()
            ], dtype=[('event', 'bool'), ('time', 'float')])

            estimator = RandomSurvivalForest(
                max_depth=max_depth
            ).fit(temp_df.loc[train_index,['size1']], survival_data_train)#.fit(temp_df.loc[train_index,['size1','placebo']], survival_data_train)

            c_index = concordance_index_censored(
                temp_df.loc[test_index,'event'], 
                temp_df.loc[test_index,'time'], 
                estimator.predict(temp_df.loc[test_index,['size1']])#.predict(temp_df.loc[test_index,['size1','placebo']])
            )

            all_scores.append(c_index[0])

    all_results.append({
        'max_depth':max_depth,
        'mean_score':np.mean(all_scores),
    })

    print(max_depth)
    print(np.mean(all_scores))

pd.DataFrame(all_results).to_csv('../results/size_only_max_depth.csv')




all_results = []

for threshold in [2,3,4,5,6,7,8]:
    x_col = f'threshold_0.{threshold}'
    for max_depth in range(2,7):
        all_scores = []

        for i in tqdm(range(50)):
            skf = StratifiedKFold(n_splits=5,shuffle=True)
            
            for i, (train_index, test_index) in enumerate(skf.split(temp_df, temp_df['event'])):

                survival_data_train = np.array([
                    (row['event'], row['time']) for _, row in temp_df.loc[train_index,:].reset_index(drop=True).iterrows()
                ], dtype=[('event', 'bool'), ('time', 'float')])
                survival_data_test = np.array([
                    (row['event'], row['time']) for _, row in temp_df.loc[test_index,:].reset_index(drop=True).iterrows()
                ], dtype=[('event', 'bool'), ('time', 'float')])

                estimator = RandomSurvivalForest(
                    max_depth = max_depth,
                    max_features = None
                ).fit(temp_df.loc[train_index,['size1',x_col]], survival_data_train)

                c_index = concordance_index_censored(
                    temp_df.loc[test_index,'event'], 
                    temp_df.loc[test_index,'time'], 
                    estimator.predict(temp_df.loc[test_index,['size1',x_col]])
                )

                all_scores.append(c_index[0])

        all_results.append({
            'threshold':threshold/10,
            'max_depth':max_depth,
            'mean_score':np.mean(all_scores)
        })

pd.DataFrame(all_results).to_csv('../results/thresholds_max_depth.csv')



all_results = []

x_cols = [f'threshold_0.{i}' for i in [2,3,4,5,6,7,8]]

x_cols.append('size1')
for max_depth in range(2,7):
    all_scores = []

    for i in tqdm(range(50)):
        skf = StratifiedKFold(n_splits=5,shuffle=True)
        
        for i, (train_index, test_index) in enumerate(skf.split(temp_df, temp_df['event'])):

            survival_data_train = np.array([
                (row['event'], row['time']) for _, row in temp_df.loc[train_index,:].reset_index(drop=True).iterrows()
            ], dtype=[('event', 'bool'), ('time', 'float')])
            survival_data_test = np.array([
                (row['event'], row['time']) for _, row in temp_df.loc[test_index,:].reset_index(drop=True).iterrows()
            ], dtype=[('event', 'bool'), ('time', 'float')])

            estimator = RandomSurvivalForest(
                max_depth = max_depth,
                max_features = None
            ).fit(temp_df.loc[train_index,x_cols], survival_data_train)

            c_index = concordance_index_censored(
                temp_df.loc[test_index,'event'], 
                temp_df.loc[test_index,'time'], 
                estimator.predict(temp_df.loc[test_index,x_cols])
            )

            all_scores.append(c_index[0])

    all_results.append({
        'max_depth':max_depth,
        'mean_score':np.mean(all_scores)
    })

pd.DataFrame(all_results).to_csv('../results/all_thresholds_max_depth.csv')






x_col = 'density_score'

all_results = []

for threshold in results_df.threshold.unique():
    for window_size in results_df.window_size.unique():
        for max_depth in range(2,7):
            temp_df = results_df[(results_df.threshold==threshold)&(results_df.window_size==window_size)].reset_index(drop=True)
            
            all_scores = []

            for i in tqdm(range(50)):
                skf = StratifiedKFold(n_splits=5,shuffle=True)
                
                for i, (train_index, test_index) in enumerate(skf.split(temp_df, temp_df['event'])):

                    survival_data_train = np.array([
                        (row['event'], row['time']) for _, row in temp_df.loc[train_index,:].reset_index(drop=True).iterrows()
                    ], dtype=[('event', 'bool'), ('time', 'float')])
                    survival_data_test = np.array([
                        (row['event'], row['time']) for _, row in temp_df.loc[test_index,:].reset_index(drop=True).iterrows()
                    ], dtype=[('event', 'bool'), ('time', 'float')])

                    estimator = RandomSurvivalForest(
                        max_depth = max_depth,
                        max_features = None
                    ).fit(temp_df.loc[train_index,['size1',x_col]], survival_data_train)

                    c_index = concordance_index_censored(
                        temp_df.loc[test_index,'event'], 
                        temp_df.loc[test_index,'time'], 
                        estimator.predict(temp_df.loc[test_index,['size1',x_col]])
                    )

                    all_scores.append(c_index[0])

            all_results.append({
                'window_size':window_size,
                'threshold':threshold,
                'max_depth':max_depth,
                'mean_score':np.mean(all_scores)
            })

            print(window_size)
            print(threshold)
            print(max_depth)
            print(np.mean(all_scores))

pd.DataFrame(all_results).to_csv('../results/density_scores_max_depth.csv')
