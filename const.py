import torch 

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
BATCH_SIZE = 100

lin_hyperparams = {
    'FP_penalty': [8.0, 5.0],
    'lr': [0.1]
}

nn_hyperparams = {
    'FP_penalty': [10.0, 5.0],
    "l2_lambda": [1e-3, 5e-3, 1e-2],  
    'lr': [3e-5],  
}