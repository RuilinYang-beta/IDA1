import numpy as np
from scipy.io import loadmat

import torch
import torch.nn as nn      
from torch.utils.data import DataLoader

from utils import EmailDataset
from utils import stratified_split, sparse_collate
from utils import train, evaluate
from utils import perceptron_loss, hinge_loss
from const import DEVICE, BATCH_SIZE
from models import LinearClassifier


# ============ load, convert, and split data ============
data = loadmat("emails.mat")
X_raw = data['X'].T             # (10000, 57173): 10000 examples, 57173 features
Y_raw = data['Y'].flatten()     # (10000,): 10000 labels
Y_raw = (Y_raw == 1).astype(np.int_)   # convert {-1, 1} encoding to {0, 1} encoding

indices = torch.from_numpy(np.vstack([X_raw.row, X_raw.col]))
X = torch.sparse_coo_tensor(indices.to(torch.int32), 
                            torch.from_numpy(X_raw.data).to(torch.float32), 
                            X_raw.shape)

Y = torch.from_numpy(Y_raw).to(torch.float32)

train_split, dev_split, test_split = stratified_split(X, Y, splits=[0.7, 0.1, 0.2], random_state=42, report=False)

# # X_train, Y_train = train    
# # X_dev, Y_dev = dev
# # X_test, Y_test = test

# ============ (A) train and save model ============

train_ds = EmailDataset(*train_split)
# dev_ds = EmailDataset(*dev)
test_ds = EmailDataset(*test_split)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, collate_fn=sparse_collate)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, collate_fn=sparse_collate)

model = LinearClassifier(X.size()[1], 2)  # .to(DEVICE)
loss_fn = nn.CrossEntropyLoss(reduction='sum')
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

epochs = 10
best_loss = float("inf")
patience, patience_counter = 3, 0
best_state = None

for t in range(epochs):
    print(f"Epoch {t}\n-------------------------------")
    avg_train_loss = train(train_dl, model, loss_fn, optimizer)
    avg_eval_loss, auc, acc, prec, rec, cm = evaluate(test_dl, model, loss_fn)
    print(f"Average training loss: {(avg_train_loss):>7f}")
    print(f"Average testing loss: {(avg_eval_loss):>7f}")
    print(f"Eval AUC: {(auc):>7f}")
    print(f"Eval accuracy: {(acc):>7f}")
    print(f"Eval precision: {(prec):>7f}")
    print(f"Eval recall: {(rec):>7f}")
    print(f"Confusion matrix:\n{cm}")

    if avg_eval_loss < best_loss:
        best_loss = avg_eval_loss
        best_state = model.state_dict()
        patience_counter = 0
    else: 
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Eval loss not improving for {patience} epochs!\nEarly stopping...")
            break

print("Done!")

# restore best model
if best_state is not None:
    model.load_state_dict(best_state)
    print(f"Loaded best model (lowest eval loss: {best_loss}).")

    torch.save(model.state_dict(), "model_perceptron.pth")
    print("Saved the best Model State to model.pth")

# ============ (B) load and eval model ============