import sys 
import os
import csv
import time 
import random
from functools import wraps
from math import prod
from itertools import product
from typing import Union, List, Tuple
from scipy.io import loadmat
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer

import torch 
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

from models import LinearClassifier
from const import DEVICE, BATCH_SIZE

Split = Tuple[torch.Tensor, torch.Tensor]

def randomness_init(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def timer(format_func=lambda elapsed, *args, **kwargs: f"\tElapsed: {elapsed:.4f} seconds"):
    """
    A decorator to time a function and print the elapsed time using a custom format function.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            result = func(*args, **kwargs)
            end = time.time()
            print(format_func(end-start, *args, **kwargs))
            return result
        return wrapper
    return decorator

class Logger:
    """
    A class to duplicate stdout to both console and a file.
    """
    def __init__(self, filename):
        self.file = open(filename, "a")
        self.stdout = sys.stdout  

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):  
        self.stdout.flush()
        self.file.flush()

class EmailDataset(Dataset):
    """
    Custom Dataset for email data.
    Args:
        X: a sparse tensor (2D) of shape (n_samples, n_features)
        Y: a normal tensor (1D) of shape (n_samples,)
        tf_transform: if True, apply TF transformation to each email vector
    """
    def __init__(self, X, Y, tf_transform=False):
        self.X = X
        self.Y = Y
        self.tf_transform = tf_transform

    def __len__(self):
        return len(self.Y)
    
    def tf_transform_fn(self, row): 
        total_words = torch.sparse.sum(row)
        tf_values = row.values() / total_words

        return torch.sparse_coo_tensor(row.indices(), tf_values, row.shape)        

    def __getitem__(self, idx):
        email = self.X[idx].coalesce()
        label = self.Y[idx]
        if self.tf_transform:
            email = self.tf_transform_fn(email)
        return email, label
    

def load_as_tensor(filepath, transposeX=False, tf_transform=False, intercept=True, report=False): 
    data = loadmat(filepath)
    X_raw = data['X']           # (57173, 10000) for `emails.mat`; (10000, 8655) for `reduced_data.mat`
    if transposeX:
        X_raw = X_raw.T             
    if tf_transform: 
        # apply TF transformation, skip IDF; because dataset is unrealistically unbalanced
        X_raw = TfidfTransformer(use_idf=False).fit_transform(X_raw).tocoo()   
    if intercept:
        # add one feature for intercept weight
        ones_col = sparse.coo_matrix(np.ones((X_raw.shape[0], 1)))
        X_raw = sparse.hstack([ones_col, X_raw], format="coo")
    Y_raw = data['Y'].flatten()     # (10000,): 10000 labels, {-1,  1} encoding

    # TODO: for testing only; comment for production
    # X_raw = X_raw.tocsr()[:1000, :].tocoo()
    # Y_raw = Y_raw[:1000]
    
    indices = torch.from_numpy(np.vstack([X_raw.row, X_raw.col]))
    X = torch.sparse_coo_tensor(indices.to(torch.int32), 
                                torch.from_numpy(X_raw.data).to(torch.float32), 
                                X_raw.shape)

    Y = torch.from_numpy(Y_raw).to(torch.float32)    
    if report: 
        print(f"Loaded data from {filepath}:")
        print(f"- X shape: {X.shape}, nnz: {X._nnz()}, density: {X._nnz()/(X.shape[0]*X.shape[1]):.6f}")
        unique, counts = torch.unique(Y, return_counts=True)
        print(f"- Y shape: {Y.shape}, class distribution:")
        for u, c in zip(unique, counts):
            print(f"  Class {u.item()}: {c.item()} ({c.item()/len(Y)*100:.1f}%)")
        print()
    return X, Y


def stratified_split(X, Y, splits:Union[int, List[float]], random_state=42, report=False):
    """
    Split a sparse tensor (X) and normal tensor (Y) into stratified subsets according to ratios in `splits`.

    Args:
        X: a tensor with layout=torch.sparse_coo (2D)
        Y: a normal tensor (1D)
        splits: list of floats, e.g. [0.8, 0.2] or [0.7, 0.1, 0.2]; 
                or an integer n, meaning n equal splits
        random_state: random seed for reproducibility
        report: if True, print class distribution in each subset

    Returns:
        List of (X_part, Y_part) tuples, each as PyTorch tensors
    """
    if isinstance(splits, int):
        n_splits = splits
        splits = [1.0 / n_splits] * n_splits

    n_samples = Y.shape[0]
    all_indices = np.arange(n_samples)
    Y_numpy = Y.cpu().numpy()

    subsets = []
    remaining_idx = all_indices
    remaining_ratio = 1.0

    # here we borrow `train_test_split`, 
    # `pseudo_test_size` is the ratio of the current split to take out
    for i, ratio in enumerate(splits):
        if i < len(splits) - 1:
            pseudo_test_size = ratio / remaining_ratio   
            pseudo_train_idx, pseudo_test_idx = train_test_split(
                remaining_idx,
                test_size=pseudo_test_size,
                stratify=Y_numpy[remaining_idx],
                random_state=random_state
            )
            subset_idx = pseudo_test_idx
            remaining_idx = pseudo_train_idx
            remaining_ratio -= ratio
        else:
            # Last chunk takes the rest
            subset_idx = remaining_idx

        # Convert to tensors
        idx_tensor = torch.from_numpy(subset_idx).to(torch.int64)
        X_part = torch.index_select(X, 0, idx_tensor)   # index_select for sparse tensor
        Y_part = Y[idx_tensor]
        subsets.append((X_part, Y_part))

    if report:
        print(f"Stratified split into {len(splits)} parts with ratios {splits}:")
        for i, (X_part, Y_part) in enumerate(subsets):
            unique, counts = torch.unique(Y_part, return_counts=True)
            print(f"Subset {i}:")
            for u, c in zip(unique, counts):
                print(f"  Class {u.item()}: {c.item()} ({c.item()/len(Y_part)*100:.1f}%)")
            print(f"  Total: {len(Y_part)} samples\n")

    return subsets  


def get_dataloader(splits:Union[Split, List[Split]], batch_size=BATCH_SIZE, shuffle=True, num_workers=0):
    if isinstance(splits, list):
        return [_get_dataloader(s, False, batch_size, shuffle, num_workers) 
                for s in splits]
    else:
        return _get_dataloader(splits, False, batch_size, shuffle, num_workers)


def _get_dataloader(split:Split, tf_transform, batch_size, shuffle, num_workers):
    X, Y = split
    dataset = EmailDataset(X, Y, tf_transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, 
                        num_workers=num_workers, collate_fn=sparse_collate)
    return dataloader

def get_hyperparam_sets(hyperparam_dict): 
    keys = hyperparam_dict.keys()
    values = hyperparam_dict.values()

    hp_sets = (
        frozenset(zip(keys, combo))   # immutable & hashable
        for combo in product(*values)
    )

    num_hp_sets = prod(len(v) for v in values)

    return hp_sets, num_hp_sets        

def append_hp_performances(hp, performances, path, aggregate=False): 
    rows = []
    if aggregate:
        for k, v in performances.items():
            if isinstance(v[0], np.ndarray): 
                performances[k] = np.sum(v, axis=0) / len(v)
            else: 
                performances[k] = float(sum(v) / len(v))

    rows.append({'hyperparams': dict(hp), **performances})

    # Collect all column names
    fieldnames = sorted({k for row in rows for k in row.keys()})

    # Write to CSV
    os.makedirs(os.path.dirname(path), exist_ok=True)        
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="") as f: 
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:      # only write header if new file
            writer.writeheader()
        writer.writerows(rows)

def merge_splits(splits:List[Split]) -> Split:
    """
    Merge a list of (X_part, Y_part) tuples into a single (X, Y) tuple.
    Args:
        splits: list of (X_part, Y_part) tuples

    Returns:
        A single (X, Y) tuple
    """
    X_merged = torch.cat([s[0] for s in splits], dim=0)
    Y_merged = torch.cat([s[1] for s in splits], dim=0)
        
    return X_merged, Y_merged


def sparse_collate(batch):
    """
    Custom collate function to batch sparse tensors.

    Args: 
        batch: list of tuples (X_i, Y_i), where X_i is a sparse tensor and Y_i is a normal tensor

    Returns:
        X_batch: a sparse tensor of shape (batch_size, n_features)
        Y_batch: a normal tensor of shape (batch_size,)
    """
    Xs, Ys = zip(*batch)  # unpack list of (X_i, Y_i)

    X_indices = []
    X_values = []

    for row, Xi in enumerate(Xs):
        col_idx = Xi._indices()                  # (1, nnz_i)
        row_idx = torch.full_like(col_idx, row)  # (1, nnz_i)
        indices = torch.cat([row_idx, col_idx], dim=0)  # (2, nnz_i)

        X_indices.append(indices)
        X_values.append(Xi._values())

    X_batch = torch.sparse_coo_tensor(
        torch.cat(X_indices, dim=1),    # (2, total_nnz)
        torch.cat(X_values),            # (total_nnz,)
        (len(batch), Xs[0].shape[0])    # (batch_size, n_features)
    )

    Y_batch = torch.stack(Ys).long()  # (batch_size,)

    return X_batch, Y_batch


def loss_fn_factory(loss_fn_name, reduction='sum', **kwargs): 
    """
    Factory function to create loss functions.
    """
    loss_fn_map = {
        'logistic': lambda logits, y: torch.maximum(-y*logits, torch.zeros_like(logits)) + torch.log(1 + torch.exp(-torch.abs(-y*logits))),
        'perceptron': lambda logits, y: torch.clamp(-y * logits, min=0), 
        'hinge': lambda logits, y: torch.clamp(1 - y * logits, min=0)
    }

    reduction_fn_map = {
        'sum': torch.sum,   
        'mean': torch.mean,
    }

    loss_fn = loss_fn_map.get(loss_fn_name)
    reduction_fn = reduction_fn_map.get(reduction) if reduction else None
    FP_penalty = kwargs.get('FP_penalty', None)
    FN_penalty = kwargs.get('FN_penalty', None)

    def func(logits, y): 
        """
        Args: 
            logits:    (batch_size,)
            y:         (batch_size,)
            reduction: how should the result be aggregated: 'sum', 'mean', or None
        """
        # base losses
        losses = loss_fn(logits, y)

        # losses with FP/FN penalties
        if FP_penalty:
            FP_mask = (y < 0 ) & (logits > 0)   
            losses[FP_mask] *= FP_penalty
        if FN_penalty: 
            FN_mask = (y > 0 ) & (logits < 0)  
            losses[FN_mask] *= FN_penalty        

        # aggregation
        if reduction_fn:
            return reduction_fn(losses) 

        return losses

    return func

@timer()
def train(train_dl, eval_dl, hp, model_cls=LinearClassifier, 
        epochs=50, log_every=5, early_stopping=True, patience=3, epsilon=1e-4, 
        eval_threshold=0, return_model=False):
    """
    Returns: 
        train_loss, eval_loss, auc, FP, FN of the model with lowest eval_loss
    """
    # unpack hyperparams
    hp = dict(hp)
    # TODO: remove default values; they are only for testing
    loss_fn_name = hp.get('loss_fn_name', 'logistic')
    l2_lambda = hp.get('l2_lambda', None)
    FP_penalty = hp.get('FP_penalty', None)
    lr = hp.get('lr', 0.1 if model_cls == LinearClassifier else 5e-5)

    # init loss_fn, model, optimizer
    loss_fn = loss_fn_factory(loss_fn_name, reduction="sum", FP_penalty=FP_penalty)
    n_features = train_dl.dataset.X.shape[1]
    model = model_cls(n_features)  # d_in = n_features; d_out = 1
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    patience_counter = 0

    bests = {
        'train_loss': None,
        'eval_loss': float('inf'),
        'auc': None,
        'prec': None, 
        'rec': None,
        'f1': None,
        'cm': None, 
    }

    for t in range(epochs):
        train_loss = train_epoch(train_dl, model, loss_fn, optimizer, l2_lambda=l2_lambda)
        eval_loss, auc, prec, rec, f1, cm = None, None, None, None, None, None
        if eval_dl:  # can be None when training on full data
            eval_loss, auc, prec, rec, f1, cm = evaluate(eval_dl, model, loss_fn, threshold=eval_threshold)

        if log_every: 
            if t % log_every == 0 or t == epochs - 1:
                print(f"-------------------------------\nEpoch {t}")
                print(f"- train loss: {train_loss:>7f}")
                if eval_dl: 
                    print(f"- dev loss: {eval_loss:>7f}; auc: {auc:>7f}")
                    print(cm)

        # --------------- patience-based early stopping ---------------
        if early_stopping: 
            if eval_dl and eval_loss < bests['eval_loss'] - epsilon:
                bests['train_loss'] = train_loss
                bests['eval_loss'] = eval_loss
                bests['auc'] = auc
                bests['prec'] = prec
                bests['rec'] = rec
                bests['f1'] = f1
                bests['cm'] = cm
                patience_counter = 0
            else: 
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Dev loss not improving for {patience} epochs!\nEarly stopping...")
                    break

    print("Done!")    
    
    if return_model: 
        return model, bests
    else: 
        return bests


def train_epoch(dataloader, model, loss_fn, optimizer, l2_lambda=None):
    """
    Training loop for one epoch.
    Args:
        dataloader: DataLoader for training data
        model: the neural network model
        loss_fn: loss function
        optimizer: optimization algorithm

    Returns: 
        Average loss over the epoch
    """
    size = len(dataloader.dataset)
    model.train()
    epoch_loss = 0
    for batch_idx, (X, y) in enumerate(dataloader):
        X, y = X.to(DEVICE), y.to(DEVICE)

        # Compute prediction error
        logits = model(X).squeeze(-1)  # (batch_size,)
        loss = loss_fn(logits, y)      # scalar, if reduction is not None

        if l2_lambda:
            l2_norm = sum(p.pow(2.0).sum() for p in model.parameters())
            loss = loss + l2_lambda * l2_norm

        epoch_loss += loss.item()

        # loss_fn(model(X).squeeze(-1), y)  
        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return epoch_loss / size
    
def evaluate(dataloader, model, loss_fn, threshold=0):
    model.eval()
    total_loss = 0.0
    all_preds, all_logits, all_labels = [], [], []
    
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x).squeeze(-1) # (batch_size,)
            loss = loss_fn(logits, y)     # scalar, if reduction is not None
            total_loss += loss.item() 
            
            preds = torch.where(logits > threshold, 1, -1)   # encoded in {1, -1}
            all_preds.append(preds.cpu())
            all_logits.append(logits.cpu())
            all_labels.append(y.cpu())
    
    all_preds = torch.cat(all_preds)      # (N,)
    all_logits = torch.cat(all_logits)    # (N,)
    all_labels = torch.cat(all_labels)    # (N,)
    
    avg_eval_loss = total_loss / len(dataloader.dataset)
    auc = roc_auc_score(all_labels, all_logits)
    prec = precision_score(all_labels, all_preds, zero_division=np.nan)
    rec = recall_score(all_labels, all_preds, zero_division=np.nan)
    f1 = f1_score(all_labels, all_preds, zero_division=np.nan)
    cm = confusion_matrix(all_labels, all_preds)
    
    return avg_eval_loss, auc, prec, rec, f1, cm    

