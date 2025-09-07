import numpy as np
from scipy.io import loadmat

import torch
from torch.utils.data import DataLoader

from utils import EmailDataset
from utils import stratified_split, sparse_collate
from const import DEVICE, BATCH_SIZE

# # ============ load, convert, and split data ============
data = loadmat("emails.mat")
X_raw = data['X'].T             # (10000, 57173): 10000 examples, 57173 features
Y_raw = data['Y'].flatten()     # (10000,): 10000 labels

indices = torch.from_numpy(np.vstack([X_raw.row, X_raw.col]))
X = torch.sparse_coo_tensor(indices.to(torch.int32), 
                            torch.from_numpy(X_raw.data).to(torch.int32), 
                            X_raw.shape)

Y = torch.from_numpy(Y_raw).to(torch.int32)

train, dev, test = stratified_split(X, Y, splits=[0.7, 0.1, 0.2], random_state=42, report=True)

# # X_train, Y_train = train    
# # X_dev, Y_dev = dev
# # X_test, Y_test = test

# # ==================================

train_ds = EmailDataset(*train)
# dev_ds = EmailDataset(*dev)
# test_ds = EmailDataset(*test)

# train_dl = DataLoader(train, batch_size=BATCH_SIZE)
# # test_dl = DataLoader(X_test, batch_size=BATCH_SIZE)

# # for X, y in test_dataloader:
# #     print(f"Shape of X [N, C, H, W]: {X.shape}")
# #     print(f"Shape of y: {y.shape} {y.dtype}")
# #     break


# ======================== Playground =======================
sparse_collate([train_ds[0], train_ds[1]])