import sys
import os
import csv
import ast 

import numpy as np
import pandas as pd

import torch 

from utils import Logger
from utils import load_as_tensor, stratified_split, get_dataloader
from utils import get_hyperparam_sets
from utils import train, merge_splits
from utils import record_hp_performances
from const import DEVICE, lin_hyperparams
from models import LinearClassifier


# ============ load, convert, and split data ============


if __name__ == "__main__":
    # TEST_MODE: n_epochs, data size, hyperparams count 

    INNER_RESULTS_PATH = os.path.join("results", f"hpcv_performances.csv")
    OUTER_RESULTS_PATH = os.path.join("results", f"outer_performances.csv")
    LOG_PATH = "log.txt"

    to_clear = [LOG_PATH, INNER_RESULTS_PATH, OUTER_RESULTS_PATH]
    for p in to_clear: 
        if os.path.exists(p):
            os.remove(p)   

    sys.stdout = Logger("log.txt")

    N_EPOCH = 50
    K = 4
    X, Y = load_as_tensor("emails.mat")

    splits = stratified_split(X, Y, 
                            splits=K,
                            random_state=9564783, report=True)
    
    indices = list(range(K))
    
    for outie in indices:
        remaining_indices = indices[:outie] + indices[outie+1:]

        hp_sets, num_hp_sets = get_hyperparam_sets(lin_hyperparams)
        hp_performances = {}
        for hp_idx, hp in enumerate(hp_sets): 
            print(f"================ outie {outie+1}/{len(indices)}; hp set [{hp_idx+1}/{num_hp_sets}] ================")
            print(f"================ hp: {hp} ================")
            # record the best result of K-1 fold cross validation
            # each inner list will have K-1 such values
            hp_performances[hp] = {
                'train_losses': [],
                'dev_losses': [],
                'aucs': [], 
                'cms': [], 
                'precs': [],
                'recs': []
            }

            for j_idx, j in enumerate(remaining_indices):
                print(f"---- Cross Validation Fold [{j_idx+1}/{K-1}] ----")
                print(f"test fold: {outie}; dev fold: {j}; train folds: {[idx for idx in remaining_indices if idx != j]}")
                # (X_part,Y_part)
                dev_set = splits[j]
                # [ (X_part,Y_part), ...]
                train_sets = [splits[k] for k in remaining_indices if k != j]
                train_set = merge_splits(train_sets)
                train_dl, dev_dl = get_dataloader([train_set, dev_set], tf_transform=dict(hp).get('TF_transform'))

                train_loss, eval_loss, eval_auc, eval_cm, eval_prec, eval_rec = train(train_dl, dev_dl, hp, epochs=N_EPOCH, log_every=5, early_stopping=True, patience=5)
                hp_performances[hp]['train_losses'].append(train_loss)
                hp_performances[hp]['dev_losses'].append(eval_loss)
                hp_performances[hp]['aucs'].append(eval_auc)
                hp_performances[hp]['cms'].append(eval_cm)
                hp_performances[hp]['precs'].append(eval_prec)
                hp_performances[hp]['recs'].append(eval_rec)


            # for a certain outie-hp combo, average the performance across inner CV folds
            print(f"--------------- outie {outie+1}/{len(indices)}; hp set [{hp_idx+1}/{num_hp_sets}] average CV performance ---------------")
            hp_train_loss = sum(hp_performances[hp]['train_losses']) / len(hp_performances[hp]['train_losses'])
            hp_eval_loss = sum(hp_performances[hp]['dev_losses']) / len(hp_performances[hp]['dev_losses'])
            hp_auc = sum(hp_performances[hp]['aucs']) / len(hp_performances[hp]['aucs'])
            hp_cm = np.sum(hp_performances[hp]['cms'], axis=0) / len(hp_performances[hp]['cms'])  # element-wise average confusion matrix
            hp_prec = sum(hp_performances[hp]['precs']) / len(hp_performances[hp]['precs'])
            hp_rec = sum(hp_performances[hp]['recs']) / len(hp_performances[hp]['recs'])
            print(f"- train loss: {hp_train_loss:>7f}; dev loss: {hp_eval_loss:>7f}; auc: {hp_auc:>7f}; prec: {hp_prec:>7f}; rec: {hp_rec:>7f}")
            print(hp_cm)


        # --------------- save performances per outie ---------------
        # for a certain outie, hp_performances has all CV results for each hp set
        # aggregate: if True, CV results will be averaged
        record_hp_performances(hp_performances, outie, INNER_RESULTS_PATH, aggregate=True)

    # --------------- choose the best hyperparam set ---------------        
    df = pd.read_csv(INNER_RESULTS_PATH)
    # print(df.loc[df.groupby('outer_fold')['dev_losses'].idxmin(), ['outer_fold', 'dev_losses', 'hyperparams']])
    outer_results = []
    for outie in indices: 
        print(f"================ eval best hp set on outie {outie+1}/{len(indices)} ================")
        filtered = df[df['outer_fold'] == outie]
        row = filtered.loc[filtered['dev_losses'].idxmin()]
        hp = row['hyperparams']
        hp = ast.literal_eval(hp)

        # train the best hyperparam on the merged train+dev set, and evaluate on the outie test set
        test_set = splits[outie]
        train_sets = [splits[k] for k in indices if k != outie]
        train_set = merge_splits(train_sets)
        train_dl, test_dl = get_dataloader([train_set, test_set], tf_transform=dict(hp).get('TF_transform'))  

        train_loss, eval_loss, eval_auc, eval_cm, eval_prec, eval_rec = train(train_dl, test_dl, hp, epochs=N_EPOCH, log_every=5, early_stopping=True, patience=5)      
        row = {'outer_fold': outie, 'hyperparams': hp, 
                'train_loss': train_loss, 'eval_loss': eval_loss, 
                'eval_auc': eval_auc, 'eval_cm': eval_cm.tolist(),
                'eval_prec': eval_prec, 'eval_rec': eval_rec}
        outer_results.append(row)

    # Write to CSV
    os.makedirs(os.path.dirname(OUTER_RESULTS_PATH), exist_ok=True)        
    file_exists = os.path.isfile(OUTER_RESULTS_PATH)
    with open(OUTER_RESULTS_PATH, "a", newline="") as f: 
        writer = csv.DictWriter(f, fieldnames=sorted(row.keys()))
        if not file_exists:      # only write header if new file
            writer.writeheader()
        writer.writerows(outer_results)

