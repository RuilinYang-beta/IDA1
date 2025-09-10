import torch 
import torch.nn as nn  
from torch.utils.data import Dataset
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_auc_score

from const import DEVICE

class EmailDataset(Dataset):
    """
    Custom Dataset for email data.
    Args:
        X: a sparse tensor (2D) of shape (n_samples, n_features)
        Y: a normal tensor (1D) of shape (n_samples,)
        transform: optional function to transform the email data
        target_transform: optional function to transform the labels
    """
    def __init__(self, X, Y, transform=None, target_transform=None):
        self.X = X
        self.Y = Y
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, idx):
        email = self.X[idx]
        label = self.Y[idx]
        if self.transform:
            email = self.transform(email)
        if self.target_transform:
            label = self.target_transform(label)
        return email, label
    

def stratified_split(X, Y, splits, random_state=42, report=False):
    """
    Split a sparse tensor (X) and normal tensor (Y) into stratified subsets according to ratios in `splits`.

    Args:
        X: a tensor with layout=torch.sparse_coo (2D)
        Y: a normal tensor (1D)
        splits: list of floats, e.g. [0.8, 0.2] or [0.7, 0.1, 0.2]
        random_state: random seed for reproducibility
        report: if True, print class distribution in each subset

    Returns:
        List of (X_part, Y_part) tuples, each as PyTorch tensors
    """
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
        for i, (X_part, Y_part) in enumerate(subsets):
            unique, counts = torch.unique(Y_part, return_counts=True)
            print(f"Subset {i}:")
            for u, c in zip(unique, counts):
                print(f"  Class {u.item()}: {c.item()} ({c.item()/len(Y_part)*100:.1f}%)")
            print(f"  Total: {len(Y_part)} samples\n")

    return subsets    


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


def train(dataloader, model, loss_fn, optimizer):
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
        epoch_loss += loss.item()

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
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=np.nan)
    rec = recall_score(all_labels, all_preds, zero_division=np.nan)
    cm = confusion_matrix(all_labels, all_preds)
    
    return avg_eval_loss, auc, acc, prec, rec, cm    
    # return avg_eval_loss, acc, prec, rec, cm    


def logistic_loss(logits, y, FP_penalty:float=None, FN_penalty:float=None): 
    z = -y * logits
    base = torch.maximum(z, torch.zeros_like(logits)) + torch.log(1 + torch.exp(-torch.abs(z))) # more stable implementation of softplus
    if FP_penalty:
        FP_mask = (y < 0 ) & (logits > 0)   
        # print(f"type(y): {type(y)}; y.size(): {y.size()}; y.dtype: {y.dtype}")
        # print(f"type(logits): {type(logits)}; logits.size(): {logits.size()}; logits.dtype: {logits.dtype}")
        # print(f"type(base): {type(base)}; len(base): {len(base)}; base[0].size(): {base[0].size()}; base[0].dtype: {base[0].dtype}")
        # print(f"type(FP_mask): {type(FP_mask)}; FP_mask.size(): {FP_mask.size()}; FP_mask.dtype: {FP_mask.dtype}")
        base[FP_mask] *= FP_penalty
    if FN_penalty: 
        FN_mask = (y > 0 ) & (logits < 0)  
        base[FN_mask] *= FN_penalty
    return base



def loss_fn_factory(loss_fn_name, reduction='sum'): 
    """
    Factory function to create loss functions.
    """
    softplus_try = nn.Softplus()

    loss_fn_map = {
        # 'logistic': lambda logits, y: torch.maximum(-y*logits, torch.tensor((0))) + torch.log(1 + torch.exp(-torch.abs(-y*logits))), # more stable implementation of softplus
        'logistic': lambda logits, y: logistic_loss(logits, y),
        'perceptron': lambda logits, y: torch.clamp(-y * logits, min=0), 
        'hinge': lambda logits, y: torch.clamp(1 - y * logits, min=0)
    }

    reduction_fn_map = {
        'sum': torch.sum,   
        'mean': torch.mean,
    }
    
    assert loss_fn_name in loss_fn_map, f"Invalid loss function name: {loss_fn_name}"
    assert reduction in reduction_fn_map or reduction is None, f"Invalid reduction: {reduction}"

    loss_fn = loss_fn_map.get(loss_fn_name)

    def func(logits, y, reduction=reduction): 
        """
        Args: 
            logits:    (batch_size,)
            y:         (batch_size,)
            reduction: how should the result be aggregated: 'sum', 'mean', or None
        """

        losses = loss_fn(logits, y)
        # print(f"logits: {logits}")
        # print(f"losses: {losses}")
        # print(f"logits.size(): {logits.size()}")
        # print(f"y.size(): {y.size()}")
        # print(f"losses.size(): {losses.size()}")
        # print(f"losses: {losses}")

        if reduction is None: 
            return losses
        
        reduction_fn = reduction_fn_map.get(reduction)

        return reduction_fn(losses) 

    return func
