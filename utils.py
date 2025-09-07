import torch 
from torch.utils.data import Dataset
import numpy as np
from sklearn.model_selection import train_test_split

class EmailDataset(Dataset):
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

    Y_batch = torch.stack(Ys)

    print(f"Batch X shape: {X_batch.shape}, Y shape: {Y_batch.shape}")
    print(type(X_batch), type(Y_batch))

    return X_batch, Y_batch


