from datasets import Dataset, DatasetDict

def split_dataset(dataset: Dataset, val_split: float = 0.1, test_split: float = 0.1, seed: int = 42) -> DatasetDict:
    """
    Splits a single Dataset into train, validation, and test sets.
    
    Args:
        dataset: Input Dataset object.
        val_split: Percentage of data allocated for validation.
        test_split: Percentage of data allocated for testing.
        seed: Random seed for reproducibility.
        
    Returns:
        A DatasetDict containing 'train', 'validation', and 'test' keys.
    """
    # Safety checks
    total_split = val_split + test_split
    if total_split >= 1.0 or total_split < 0.0:
        raise ValueError(f"Sum of val_split and test_split must be between 0.0 and 1.0. Got: {total_split}")

    # First split off the test set
    if test_split > 0.0:
        test_size = test_split
        # split returns Train/Test
        train_test = dataset.train_test_split(test_size=test_size, seed=seed)
        remaining_dataset = train_test["train"]
        test_dataset = train_test["test"]
    else:
        remaining_dataset = dataset
        test_dataset = None

    # Next split off the val set from remaining
    if val_split > 0.0:
        # Adjusted val_size based on remaining data
        val_size = val_split / (1.0 - test_split) if test_split < 1.0 else val_split
        train_val = remaining_dataset.train_test_split(test_size=val_size, seed=seed)
        train_dataset = train_val["train"]
        val_dataset = train_val["test"]
    else:
        train_dataset = remaining_dataset
        val_dataset = None

    splits = {"train": train_dataset}
    if val_dataset is not None:
        splits["val"] = val_dataset
    if test_dataset is not None:
        splits["test"] = test_dataset
        
    return DatasetDict(splits)
