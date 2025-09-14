import torch 

DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
BATCH_SIZE = 100

lin_hyperparams = {
    'loss_fn_name': ['logistic', 'perceptron'], 
    'TF_transform': [False, True],
    'l2_lambda': [None, 1e-5],
    'FP_penalty': [None, 1.2],
    'lr': [5e-4, 1e-3]
}