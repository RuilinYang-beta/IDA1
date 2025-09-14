

def get_kfold_splits(equal_splits, report=False): 
    # from equal_splits to kfold_splits: one test split, rest merge as one train split
    # [  ( (X_train, Y_train), (X_test, Y_test) ), ... ] 
    kfolds = []
    for test_idx in range(len(equal_splits)):
        # (X_part, Y_part)
        test_split = equal_splits[test_idx]
        # [ (X_part, Y_part), ... ] 
        train_splits = [equal_splits[i] for i in range(len(equal_splits)) if i != test_idx]
        # merge all train_splits into one train_split
        X_train = torch.cat([s[0] for s in train_splits], dim=0)
        Y_train = torch.cat([s[1] for s in train_splits], dim=0)
        # (X_part, Y_part)
        train_split = (X_train, Y_train)
        kfolds.append((train_split, test_split))    

        if report: 
            print(f"kfold_split {test_idx}:\n-------------------------------")
            print(f"Train split shape: {train_split[0].shape}, {train_split[1].shape}")
            print(f"Test split shape: {test_split[0].shape}, {test_split[1].shape}")
    
    return kfolds

def get_kfold_bundles(splits): 
    bundles = []
    for split in splits:
        train_split, test_split = split

        train_ds = EmailDataset(*train_split)
        test_ds = EmailDataset(*test_split)

        train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, collate_fn=sparse_collate)
        test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, collate_fn=sparse_collate)

        model = LinearClassifier(train_split[0].size()[1], 1)  # d_in = n_features; d_out = 1
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

        bundles.append({"train_dl": train_dl, 
                        "test_dl": test_dl, 
                        "model": model, 
                        "optimizer": optimizer})
    return bundles


def get_training_bundles(tf): 
    X, Y = load_as_tensor("emails.mat", tf_transform=tf)

    # [ (X_part, Y_part), ... ] 
    splits = stratified_split(X, Y, 
                            splits=[0.6, 0.2, 0.2],  # train, dev, test
                            random_state=9564783, report=True)

    # [  ( (X_train, Y_train), (X_test, Y_test) ), ... ] 
    # kfold_splits = get_kfold_splits(equal_splits, report=False)

    # [ (train_dl, test_dl, model, optimizer), ... ]
    # bundles = get_kfold_bundles(kfold_splits)

    # return bundles # train_dl, dev_dl, test_dl

    dataloaders = []
    for split in splits:
        ds = EmailDataset(*split)
        dl = DataLoader(ds, batch_size=BATCH_SIZE, collate_fn=sparse_collate)
        dataloaders.append(dl)
    return dataloaders    # train_dl, dev_dl, test_dl