import json
import argparse
import os
import time
import sys
import numpy as np

sys.path.append(".")
sys.path.append("cirkit")

import torch
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from tabpfn_extensions import unsupervised
from tabpfn_extensions import TabPFNClassifier, TabPFNRegressor
from tabpfn_extensions.utils import get_max_num_classes

from src.preprocessors.compose import Compose
from src.preprocessors.df_type_conversion import TypeConversion
from src.preprocessors.string_to_int import StringToInt
from src.preprocessors.to_tensor import ToTensor

TABPFN_MAX_CATS = get_max_num_classes(TabPFNClassifier())

TABDIFF_PATHS = [
    f"data/{name}" for name in ["adult", "beijing", "default", "diabetes", "magic",  "news", "shoppers"]
]

COND_PERCENTAGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

DIGITS = 4

def randomly_mask_values(df: pd.DataFrame, *, mask_fraction: float):
    """
    Randomly mask a fraction of values in a DataFrame by setting them to NaN.
    This corresponds to MCAR masking.

    This implementation:
    - validates mask_fraction
    - builds a boolean mask using flat indices (works for mixed dtypes)
    - applies pandas.DataFrame.mask to set values to NaN
    """

    df_masked = df.copy()
    mask = np.random.rand(*df.shape) < mask_fraction
    return df_masked.mask(mask), mask

def load_train_test_dataset(dataset_name):
    train_df = pd.read_csv(f"data/{dataset_name}/train.csv")
    test_df = pd.read_csv(f"data/{dataset_name}/test.csv")
    with open(f"data/{dataset_name}/info.json") as f:
        info_json = json.load(f)
    return train_df, test_df, info_json

def preprocess_datasets(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        categorical_features: list[int],
        use_only_ordinal: bool = False,
    ):
    # Encode the categorical data as integer values to pass to TabPFN
    if use_only_ordinal:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
    else:
        preprocessors = [
            TypeConversion(cat_max_states=160,
                            int_max_states=None),
            # NanHandler(handle_inflated_values=True, handle_missing_values=False), # TabPFN states you should not preprocess data
            # Dequantization(dequantize=True, dequantize_all_floats=False), # This should not be needed for TabPFN
            # QuantileNormalizer(), # TabPFN states that you should not scale data
            StringToInt(),
            ToTensor(),
        ]
        encoder = Compose(preprocessors)

    train_df_encoded = train_df.copy()
    test_df_encoded = test_df.copy()

    if use_only_ordinal:
        train_df_encoded.iloc[:, categorical_features] = encoder.fit_transform(
            train_df_encoded.iloc[:, categorical_features]
        )
        train_preprocessed = torch.from_numpy(train_df_encoded.values.astype("float32")).float()
        feature_names = train_df_encoded.columns

        test_preprocessed = encoder.transform(
            test_df_encoded.iloc[:, categorical_features]
        )
    else:
        train_preprocessed = encoder.fit_transform(train_df_encoded)
        test_preprocessed = encoder.transform(test_df_encoded)

        feature_names = encoder.preprocessors[-1].parameters["names"]

    return train_preprocessed, test_preprocessed, feature_names, encoder

def invert_preprocess_dataset(
        synthetic_data_raw,
        encoder,
        categorical_features,
        use_only_ordinal = False,
    ):
    if use_only_ordinal:
            synthetic_data = synthetic_data_raw.copy()
            synthetic_data.iloc[:, categorical_features] = encoder.inverse_transform(synthetic_data.iloc[:, categorical_features])
            synthetic_data_df = synthetic_data.copy()
    else:
        if isinstance(synthetic_data_raw, pd.DataFrame):
            synthetic_data = synthetic_data_raw.copy()
            synthetic_data_tensor = torch.tensor(synthetic_data.values)
        elif isinstance(synthetic_data_raw, np.ndarray):
            synthetic_data_tensor = torch.from_numpy(synthetic_data_raw).float()
        else:
            synthetic_data_tensor = synthetic_data_raw.clone().detach()
        assert isinstance(synthetic_data_tensor, torch.Tensor), "Expected tensor in inverse preprocessing"
        synthetic_data_df = encoder.reverse_transform(synthetic_data_tensor)

    return synthetic_data_df

def get_categorical_columns(
        train_df: pd.DataFrame,
        data_info_file: dict,
    ):
    categorical_features = data_info_file["cat_col_idx"]
    numerical_features = data_info_file["num_col_idx"]

    # Add target label to list of categorical features if required
    task_type = data_info_file["task_type"]
    target_col_idx = data_info_file["target_col_idx"]
    if task_type == "binclass":
        categorical_features += target_col_idx

    # Set numerical features with sufficiently few values to be handled as categorical
    for num_idx in numerical_features:
        if len(train_df.iloc[:, num_idx].value_counts()) <= TABPFN_MAX_CATS:
            categorical_features.append(num_idx)

    return categorical_features, numerical_features

def conditional_sample_tabpfn(
        dataset_name,
        train_df,
        test_df_masked,
        dataset_info_file,
        output_data_dir,
        repeat_idx,
        overwrite = False,
        n_permutations = 3,
        use_only_ordinal = False,
        device_idx = -1,
    ):
    if device_idx >= 0:
            device = f"cuda:{device_idx}"
    elif device_idx == -1:
        device = "cpu"
    else:
        raise ValueError("Incorrectly specified device index")

    # Check if sample already exists
    output_dir = os.path.join(output_data_dir, dataset_name, f"run_{repeat_idx}")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(
        output_dir,
        f"tabpfn_{dataset_name}_run_{repeat_idx}_perms_{n_permutations}_new.csv"
    )
    if os.path.exists(output_path) and not overwrite:
        print("Skipping generating existing file:", output_path)
        return 2

    # Create TabPFN model
    tabpfn_model = unsupervised.TabPFNUnsupervisedModel(
        tabpfn_clf=TabPFNClassifier(device=device),
        tabpfn_reg=TabPFNRegressor(device=device),
    )

    # Get list of categorical feature indices from the dataset
    # (using some heuristic)
    categorical_features, numerical_features = get_categorical_columns(
        train_df,
        dataset_info_file,
    )
    tabpfn_model.set_categorical_features(categorical_features)
    
    # Fit TabPFN on preprocessed train_df (complete)
    train_tensor, test_tensor, feature_names, encoder = preprocess_datasets(
        train_df=train_df,
        test_df=test_df_masked,
        categorical_features=categorical_features,
        use_only_ordinal=use_only_ordinal
    )
    tabpfn_model.fit(train_tensor.cpu())

    # Impute masked test dataset
    imputed_test_tensor = tabpfn_model.impute(
        X=test_tensor.cpu(),
        t=1.0, # Should correspond to sampling from "encoded distribution"
        n_permutations=n_permutations,
    )

    imputed_test_df = invert_preprocess_dataset(
        imputed_test_tensor,
        encoder=encoder,
        categorical_features=categorical_features,
        use_only_ordinal=use_only_ordinal
    )

    # Save to csv
    imputed_test_df.to_csv(output_path, index=False)
    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic data using TabPFN in the format expected by the repo")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["adult", "beijing", "default", "diabetes", "magic", "news", "shoppers", "all"],
                        help="Which dataset to generate a synthetic dataset for.")
    parser.add_argument("--output-data-dir", required=True,
                        help="The directory in which to store the generated data.")
    parser.add_argument("--num-repeats", type=int, default=5,
                        help="Number of times to regenerate a dataset to be able to compute standard deviations. (Default: 5)")
    parser.add_argument("--save-raw", action="store_true", default=False,
                        help="Whether to save the raw generated dataset before inverting the encoding. (Default: False)")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="Whether to overwrite existing samples with newly generated ones. (Default: False)")
    parser.add_argument("--n-permutations", type=int, default=3,
                        help="The number of permutations to use for TabPFN's conditional generation. (Default: 3)")
    parser.add_argument("--use-only-ordinal", action="store_true", default=False,
                        help="Whether the use TabPC's preprocessing pipeline or just the sklearn OrdinalEncoder. (Default: False)")
    parser.add_argument("--max-failures", type=int, default=3,
                        help="The maximum number of failed generations to allow before skipping to the next sample.")
    parser.add_argument("--device-idx", type=int, default=-1,
                        help="Device to use (-1 for CPU, >= 0 for CUDA).")
    args = parser.parse_args()

    datasets = ["adult", "beijing", "default", "diabetes", "magic", "news", "shoppers"] if args.dataset == "all" else [args.dataset]

    generation_times = {}

    for dataset in datasets:
        generation_times[dataset] = {}
        for repeat_idx in range(args.num_repeats):
            print(f"Dataset: {dataset}, Repeat Index: {repeat_idx}")
            failure_count = 0
            while failure_count < args.max_failures:
                print(f"Failure_count: {failure_count}")
                try:
                    start_time = time.time()
                    train_df, test_df, info_file = load_train_test_dataset(dataset)
                    mask = np.load(f"data/{dataset}/masks/rate30/MCAR/test_mask_{repeat_idx}.npy")
                    test_df_masked = test_df.mask(mask)
                    status = conditional_sample_tabpfn(
                        dataset_name=dataset,
                        train_df=train_df,
                        test_df_masked=test_df_masked,
                        dataset_info_file=info_file,
                        output_data_dir=args.output_data_dir,
                        repeat_idx=repeat_idx,
                        overwrite=args.overwrite,
                        n_permutations=args.n_permutations,
                        use_only_ordinal=args.use_only_ordinal,
                        device_idx=args.device_idx
                    )
                    elapsed_time = time.time() - start_time
                    if status == 0:
                        generation_times[dataset][repeat_idx] = elapsed_time
                    break
                except Exception as e:
                    print(f"Error for dataset {dataset} and repeat {repeat_idx}: {e}")
                    failure_count += 1
            if failure_count == args.max_failures:
                generation_times[dataset][repeat_idx] = -1
    
    # Save generation times
    gen_times_pattern = f"generation_times_{args.dataset}_perms_{args.n_permutations}"
    gen_times_path = os.path.join(args.output_data_dir, f"{gen_times_pattern}.json")
    if not args.overwrite:
        while os.path.exists(gen_times_path):
            gen_times_pattern += "_new"
            gen_times_path = os.path.join(args.output_data_dir, f"{gen_times_pattern}.json")
    with open(gen_times_path, "w") as f:
        json.dump(generation_times, f, indent=4)
