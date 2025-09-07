import torch
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from utils import stratified_split

# ============ load data ============
data = loadmat("emails.mat")
X_raw = data['X'].T             # (10000, 57173): 10000 examples, 57173 features
Y_raw = data['Y'].flatten()     # (10000,): 10000 labels

# # ============ convert to torch tensors ============

indices = torch.from_numpy(np.vstack([X_raw.row, X_raw.col]))
X = torch.sparse_coo_tensor(indices.to(torch.int32), 
                            torch.from_numpy(X_raw.data).to(torch.int32), 
                            X_raw.shape)

Y = torch.from_numpy(Y_raw).to(torch.int32)


train, dev, test = stratified_split(X, Y, splits=[0.7, 0.1, 0.2], random_state=42)

X_train, Y_train = train    
X_dev, Y_dev = dev
X_test, Y_test = test
# # ============ split with stratification ============
# n_samples = Y.shape[0]
# indices = np.arange(n_samples)
# Y_numpy = Y.detach().cpu().numpy()

# # Split indices 
# train_idx, test_idx = train_test_split(
#     indices, 
#     test_size=0.2, 
#     stratify=Y_numpy,
#     random_state=42
# )

# # Convert to tensors
# train_idx = torch.from_numpy(train_idx)
# test_idx = torch.from_numpy(test_idx)

# # Index the tensors
# X_train = torch.index_select(X, 0, train_idx)  # sparse tensor indexing
# X_test  = torch.index_select(X, 0, test_idx)
# Y_train = Y[train_idx]
# Y_test = Y[test_idx]

# Check stratification worked
print("Original distribution:")
unique, counts = torch.unique(Y, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Class {u.item()}: {c.item()} ({c.item()/len(Y)*100:.1f}%)")

print("\nTrain set distribution:")
unique, counts = torch.unique(Y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Class {u.item()}: {c.item()} ({c.item()/len(Y_train)*100:.1f}%)")

print("\nTest set distribution:")
unique, counts = torch.unique(Y_test, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Class {u.item()}: {c.item()} ({c.item()/len(Y_test)*100:.1f}%)")

print(f"\nShapes:")
print(f"X_train: {X_train.shape}, Y_train: {Y_train.shape}")
print(f"X_test: {X_test.shape}, Y_test: {Y_test.shape}")



# ==================================


