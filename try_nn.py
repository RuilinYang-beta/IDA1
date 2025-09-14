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
from models import LinearClassifier, FeedForwardNet

"""
No KFold CV for Neural Network - couldn't afford that. 
Just Triple CV - train, choose hyperparam, test. 
"""
# ============ load, convert, and split data ============


if __name__ == "__main__":
    # TEST_MODE: n_epochs, data size, hyperparams count 
    randomness_init(42)

    INNER_RESULTS_PATH = os.path.join("nn_results", f"hpcv_performances.csv")
    OUTER_RESULTS_PATH = os.path.join("nn_results", f"outer_performances.csv")
    LOG_PATH = os.path.join("nn_results", f"log.txt")

    paths = [LOG_PATH, INNER_RESULTS_PATH, OUTER_RESULTS_PATH]
    for p in paths: 
        if os.path.exists(p):
            os.remove(p)   
        os.makedirs(os.path.dirname(p), exist_ok=True)                    

    sys.stdout = Logger(LOG_PATH)

    N_EPOCH = 100
    K = 3
    X, Y = load_as_tensor("reduced_data.mat", transposeX=False, report=True)

    train_split, dev_split, test_split = stratified_split(X, Y, 
                                            splits=[0.7, 0.15, 0.15],
                                            random_state=9564783, report=True)
    
    hp_sets, num_hp_sets = get_hyperparam_sets(nn_hyperparams)
    for hp_idx, hp in enumerate(hp_sets): 
        print(f"================ hp set [{hp_idx+1}/{num_hp_sets}] ================")
        print(f"================ hp: {hp} ================")
        # record the best result of K fold cross validation
        # each inner list will have K such values
        hp_performances = {
            'train_losses': None,
            'dev_losses': None,
            'aucs': None,
            'precs': None,
            'recs': None,
            'f1s': None,
            'cms': None,
        }

        train_dl, dev_dl = get_dataloader([train_split, dev_split])

        train_loss, eval_loss, eval_auc, eval_prec, eval_rec, eval_f1, eval_cm  = train(train_dl, dev_dl, hp, 
                                                                                        model_cls=FeedForwardNet, 
                                                                                        epochs=N_EPOCH, patience=5, epsilon=0, 
                                                                                        log_every=1)
        hp_performances['train_losses'] = train_loss
        hp_performances['dev_losses'] = eval_loss
        hp_performances['aucs'] = eval_auc
        hp_performances['precs'] = eval_prec
        hp_performances['f1s'] = eval_f1
        hp_performances['recs'] = eval_rec
        hp_performances['cms'] = eval_cm


        print(f"--------------- hp set [{hp_idx+1}/{num_hp_sets}] performance ---------------")
        for k, v in hp_performances.items():
            print(f"{k}: {v}")

        # --------------- save performances per hp ---------------
        append_hp_performances(hp, hp_performances, INNER_RESULTS_PATH, aggregate=False)

    # --------------- choose the best hyperparam set, train on cv_split, get estimation ---------------  
    df = pd.read_csv(INNER_RESULTS_PATH)
    row = df.loc[df['dev_losses'].idxmin()]
    hp = row['hyperparams']
    hp = ast.literal_eval(hp)

    print(f"=============== outer evaluation ================")       
    print(f"================ best hp: {hp} ================")  
    # train the best hyperparam on the merged train+dev set, and evaluate on the test set
    full_train_split = merge_splits([train_split, dev_split])
    train_dl, test_dl = get_dataloader([full_train_split, test_split])  

    train_loss, eval_loss, eval_auc, eval_prec, eval_rec, eval_f1, eval_cm = train(train_dl, test_dl, hp, 
                                                                                model_cls=FeedForwardNet, 
                                                                                epochs=N_EPOCH, patience=5, epsilon=0, 
                                                                                log_every=1)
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
    train_dl = get_dataloader((X,Y))  
    model, _ = train(train_dl, None, hp, model_cls=FeedForwardNet, epochs=N_EPOCH, return_model=True) 
    torch.save(model.state_dict(), "model_nn.pth")
    print("model saved to model_nn.pth")

