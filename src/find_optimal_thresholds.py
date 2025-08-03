import pandas as pd
import numpy as np
import random
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from scipy.stats import ttest_rel

def load_data():
    results_df = pd.read_csv('../results/density_scores.csv')
    cps2 = pd.read_csv('/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Data/mayo_ml_brca_cps2.csv')
    cps3 = pd.read_csv('/tmp/m271367/sherman_radisky/24-006496 - ML ACS/Data/mayo_ml_brca_cps3.csv')
    cps2['study'] = 'cps2'
    cps3['study'] = 'cps3'
    all_cps = pd.concat([cps2, cps3])

    results_df = results_df.merge(all_cps, how='left', left_on='uid', right_on='CURRENT_LABEL')
    results_df['event'] = results_df['primbrcadth'] == 1
    results_df['time'] = results_df['overallmort_time'].fillna(results_df['overallmort_time'].max())
    return results_df

def evaluate_model(temp_df, y_col):
    all_p_values, all_t_stats, all_diffs = [], [], []

    for _ in range(100):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        temp_df['placebo'] = random.sample(temp_df[y_col].tolist(), len(temp_df))
        single_scores, dual_scores = [], []

        for train_idx, test_idx in skf.split(temp_df, temp_df['event']):
            train = temp_df.iloc[train_idx]
            test = temp_df.iloc[test_idx]

            y_train = np.array(list(zip(train['event'], train['time'])), dtype=[('event', 'bool'), ('time', 'float')])
            y_test = np.array(list(zip(test['event'], test['time'])), dtype=[('event', 'bool'), ('time', 'float')])

            model_placebo = RandomSurvivalForest().fit(train[['size1', 'placebo']], y_train)
            model_density = RandomSurvivalForest().fit(train[['size1', y_col]], y_train)

            pred_placebo = model_placebo.predict(test[['size1', 'placebo']])
            pred_density = model_density.predict(test[['size1', y_col]])

            c_placebo = concordance_index_censored(test['event'], test['time'], pred_placebo)[0]
            c_density = concordance_index_censored(test['event'], test['time'], pred_density)[0]

            single_scores.append(c_placebo)
            dual_scores.append(c_density)

        t_stat, p_value = ttest_rel(single_scores, dual_scores)
        if t_stat >= 0:
            p_value = 1

        all_p_values.append(p_value)
        all_t_stats.append(t_stat)
        all_diffs.append(np.mean(np.array(single_scores) - np.array(dual_scores)))

    return all_p_values, all_t_stats, all_diffs

def plot_results(p_values, t_stats, diffs, output_path, title):
    plt.figure(figsize=(15, 4))

    plt.subplot(1, 3, 1)
    plt.hist(p_values)
    plt.title("P-values")

    plt.subplot(1, 3, 2)
    plt.hist(t_stats)
    plt.title("T-statistics")

    plt.subplot(1, 3, 3)
    plt.hist(diffs)
    plt.title("C-index Differences")

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def main():
    y_col = 'density_score'
    output_dir = '../results/survival_analysis_output'
    os.makedirs(output_dir, exist_ok=True)

    results_df = load_data()
    summary_results = []

    for threshold in results_df['threshold'].unique():
        for window_size in results_df['window_size'].unique():
            temp_df = results_df[(results_df['threshold'] == threshold) & 
                                 (results_df['window_size'] == window_size)].reset_index(drop=True)

            p_vals, t_stats, diffs = evaluate_model(temp_df, y_col)

            result = {
                'threshold': threshold,
                'window_size': window_size,
                'mean_p_value': np.mean(p_vals),
                'mean_t_stat': np.mean(t_stats),
                'mean_cindex_diff': np.mean(diffs)
            }
            summary_results.append(result)

            plot_path = os.path.join(output_dir, f'plot_thresh_{threshold}_win_{window_size}.png')
            title = f'Threshold {threshold}, Window {window_size}'
            plot_results(p_vals, t_stats, diffs, plot_path, title)

    # Save summary
    summary_df = pd.DataFrame(summary_results)
    summary_df.to_csv(os.path.join(output_dir, 'summary_results.csv'), index=False)

    # Print best result
    best = summary_df.loc[summary_df['mean_p_value'].idxmin()]
    print("\nBest configuration:")
    print(best)

if __name__ == "__main__":
    main()
