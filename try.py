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
from utils import append_hp_performances, randomness_init
from const import DEVICE, lin_hyperparams, nn_hyperparams
from models import LinearClassifier


# ============ load, convert, and split data ============


if __name__ == "__main__":
    # TEST_MODE: n_epochs, data size, hyperparams count 
    randomness_init(42)

    INNER_RESULTS_PATH = os.path.join("results", f"hpcv_performances.csv")
    INNER_RESULTS_PATH_AGG = os.path.join("results", f"hpcv_performances_agg.csv")
    OUTER_RESULTS_PATH = os.path.join("results", f"outer_performances.csv")
    LOG_PATH = os.path.join("results", f"log.txt")

    # to_clear = [LOG_PATH, INNER_RESULTS_PATH, INNER_RESULTS_PATH_AGG, OUTER_RESULTS_PATH]
    # for p in to_clear: 
    #     if os.path.exists(p):
    #         os.remove(p)   

    sys.stdout = Logger(LOG_PATH)

    N_EPOCH = 100
    K = 3
    X, Y = load_as_tensor("reduced_data.mat", transposeX=False, report=True)

    # outer splits: test_split will be fixed, cv_split will be further split into K-1 train and 1 dev
    cv_split, test_split = stratified_split(X, Y, 
                            splits=[0.9, 0.1],
                            random_state=9564783, report=True)
    
    cv_splits = stratified_split(cv_split[0], cv_split[1], splits=K, random_state=123456, report=True)
    cv_indices = list(range(len(cv_splits)))

    hp_sets, num_hp_sets = get_hyperparam_sets(lin_hyperparams)
    hp_performances = {}
    # for hp_idx, hp in enumerate(hp_sets): 
    #     print(f"================ hp set [{hp_idx+1}/{num_hp_sets}] ================")
    #     print(f"================ hp: {hp} ================")
    #     # record the best result of K fold cross validation
    #     # each inner list will have K such values
    #     hp_performances[hp] = {
    #         'train_losses': [],
    #         'dev_losses': [],
    #         'aucs': [], 
    #         'precs': [],
    #         'recs': [],
    #         'f1s': [],
    #         'cms': [], 
    #     }

    #     for j_idx, j in enumerate(cv_indices):
    #         print(f"---- Cross Validation Fold [{j_idx+1}/{K}] ----")
    #         print(f"dev fold: {j}; train folds: {[idx for idx in cv_indices if idx != j]}")
    #         # (X_part,Y_part)
    #         dev_set = cv_splits[j]
    #         # [ (X_part,Y_part), ...]
    #         train_sets = [cv_splits[k] for k in cv_indices if k != j]
    #         train_set = merge_splits(train_sets)
    #         train_dl, dev_dl = get_dataloader([train_set, dev_set])

    #         train_loss, eval_loss, eval_auc, eval_prec, eval_rec, eval_f1, eval_cm  = train(train_dl, dev_dl, hp, epochs=N_EPOCH)
    #         hp_performances[hp]['train_losses'].append(train_loss)
    #         hp_performances[hp]['dev_losses'].append(eval_loss)
    #         hp_performances[hp]['aucs'].append(eval_auc)
    #         hp_performances[hp]['precs'].append(eval_prec)
    #         hp_performances[hp]['f1s'].append(eval_f1)
    #         hp_performances[hp]['recs'].append(eval_rec)
    #         hp_performances[hp]['cms'].append(eval_cm)


    #     # for a certain hp, average the performance across K inner CV folds
    #     print(f"--------------- hp set [{hp_idx+1}/{num_hp_sets}] average CV performance ---------------")
    #     hp_train_loss = sum(hp_performances[hp]['train_losses']) / len(hp_performances[hp]['train_losses'])
    #     hp_eval_loss = sum(hp_performances[hp]['dev_losses']) / len(hp_performances[hp]['dev_losses'])
    #     hp_auc = sum(hp_performances[hp]['aucs']) / len(hp_performances[hp]['aucs'])
    #     hp_cm = np.sum(hp_performances[hp]['cms'], axis=0) / len(hp_performances[hp]['cms'])  # element-wise average confusion matrix
    #     hp_prec = sum(hp_performances[hp]['precs']) / len(hp_performances[hp]['precs'])
    #     hp_rec = sum(hp_performances[hp]['recs']) / len(hp_performances[hp]['recs'])
    #     print(f"- train loss: {hp_train_loss:>7f}; dev loss: {hp_eval_loss:>7f}; auc: {hp_auc:>7f}; prec: {hp_prec:>7f}; rec: {hp_rec:>7f}")
    #     print(hp_cm)


    #     # --------------- save performances per outie ---------------
    #     # for a certain outie, hp_performances has all CV results for each hp set
    #     # aggregate: if True, CV results will be averaged
    #     # there will be only |hp_performances| rows
    #     append_hp_performances(hp, hp_performances[hp], INNER_RESULTS_PATH, aggregate=False)
    #     append_hp_performances(hp, hp_performances[hp], INNER_RESULTS_PATH_AGG, aggregate=True)

    # --------------- choose the best hyperparam set, train on cv_split, get estimation ---------------     
    print(f"=============== outer evaluation ================")   
    df = pd.read_csv(INNER_RESULTS_PATH_AGG)
    row = df.loc[df['dev_losses'].idxmin()]
    hp = row['hyperparams']
    hp = ast.literal_eval(hp)

    # train the best hyperparam on the merged train+dev set, and evaluate on the outie test set
    train_dl, test_dl = get_dataloader([cv_split, test_split])  

    train_loss, eval_loss, eval_auc, eval_prec, eval_rec, eval_f1, eval_cm = train(train_dl, test_dl, hp, epochs=N_EPOCH)
    results = [{'hyperparams': hp, 
            'train_loss': train_loss, 'eval_loss': eval_loss, 
            'eval_auc': eval_auc, 'eval_cm': eval_cm.tolist(),
            'eval_prec': eval_prec, 'eval_rec': eval_rec, 'eval_f1': eval_f1}]
    print(results)

    # Write to CSV
    os.makedirs(os.path.dirname(OUTER_RESULTS_PATH), exist_ok=True)
    file_exists = os.path.isfile(OUTER_RESULTS_PATH)
    with open(OUTER_RESULTS_PATH, "a", newline="") as f: 
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        if not file_exists:      # only write header if new file
            writer.writeheader()
        writer.writerows(results)


    # --------------- train on all the data, save model ---------------  
    print(f"=============== train on all the data ================")   
    full_dl = get_dataloader((X,Y))  
    model, _ = train(full_dl, None, hp, epochs=N_EPOCH, return_model=True) 
    torch.save(model.state_dict(), "model_lin.pth")
    print("model saved to model_lin.pth")

