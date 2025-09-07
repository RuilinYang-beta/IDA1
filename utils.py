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
    


def stratified_split(X, Y, splits, random_state=42):
    """
    Convert scipy.sparse.coo_matrix (X_raw) and numpy array (Y_raw) to PyTorch tensors,
    and split them into stratified subsets according to ratios in `splits`.

    Args:
        X_raw: scipy.sparse.coo_matrix
        Y_raw: numpy array (1D)
        splits: list of floats, e.g. [0.8, 0.2] or [0.7, 0.1, 0.2]
        random_state: random seed for reproducibility

    Returns:
        List of (X_part, Y_part) tuples, each as PyTorch tensors
    """

    # ============ convert to torch tensors ============
    # indices = torch.from_numpy(np.vstack([X_raw.row, X_raw.col])).to(torch.int64)
    # values = torch.from_numpy(X_raw.data).to(torch.float32)   # use float32 unless ints are required
    # X = torch.sparse_coo_tensor(indices, values, X_raw.shape).coalesce()

    # Y = torch.from_numpy(Y_raw).to(torch.int64)

    # ============ split indices with stratification ============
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

    return subsets    