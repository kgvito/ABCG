"""Dataset class for DiffODE classification.

This module contains the dataset class for DiffODE, which handles time series data
with graph structure and missing values for classification tasks.
"""

import torch
import numpy as np
from typing import Union, Optional, Iterable

from pygrinder import fill_and_get_mask_torch, mcar
from pyists.data.dataset import TSBaseDataset


class DatasetForDiffODE(TSBaseDataset):
    """Dataset class for DiffODE classification.
    
    This class handles time series data preparation for DiffODE model,
    including missing value handling, normalization, and graph structure preparation.
    """
    
    def __getitem__(self, idx: int) -> dict:
        """Fetch data according to index and return as dictionary.
        
        Parameters
        ----------
        idx :
            The index to fetch the specified sample.
            
        Returns
        -------
        sample :
            A dictionary containing sample data with keys expected by DiffODE model.
        """
        # Use the appropriate fetch method based on data source
        if isinstance(self.data, str):  # File-based data
            sample_dict = self._fetch_data_from_file(idx)
        else:  # Array-based data
            sample_dict = self._fetch_data_from_array(idx)
            
        return sample_dict
    
    def gene_miss_mask(self, missing_mask):
        """Generate artificial missing mask.
        
        Parameters
        ----------
        missing_mask : torch.Tensor or np.ndarray
            Original missing mask where 1 indicates observed values and 0 indicates missing values.
            
        Returns
        -------
        artificial_missing_mask : torch.Tensor or np.ndarray
            Artificial missing mask where 1 indicates values to keep and 0 indicates values to artificially mask.
        """
        if self.rate == 0:
            if isinstance(missing_mask, torch.Tensor):
                return torch.ones_like(missing_mask)
            else:
                return np.ones_like(missing_mask)
        
        if isinstance(missing_mask, torch.Tensor):
            # PyTorch tensor version
            observed_indices = torch.where(missing_mask == 1)
            n_observed = len(observed_indices[0])
            
            if n_observed == 0:
                return torch.ones_like(missing_mask)
            
            n_to_mask = int(n_observed * self.rate)
            if n_to_mask == 0:
                return torch.ones_like(missing_mask)
            
            artificial_missing_mask = torch.ones_like(missing_mask)
            perm_indices = torch.randperm(n_observed)[:n_to_mask]
            mask_row_indices = observed_indices[0][perm_indices]
            mask_col_indices = observed_indices[1][perm_indices]
            artificial_missing_mask[mask_row_indices, mask_col_indices] = 0
            
            return artificial_missing_mask
        else:
            # NumPy array version
            observed_indices = np.where(missing_mask == 1)
            n_observed = len(observed_indices[0])
            
            if n_observed == 0:
                return np.ones_like(missing_mask)
            
            n_to_mask = int(n_observed * self.rate)
            if n_to_mask == 0:
                return np.ones_like(missing_mask)
            
            artificial_missing_mask = np.ones_like(missing_mask)
            perm_indices = np.random.permutation(n_observed)[:n_to_mask]
            mask_row_indices = observed_indices[0][perm_indices]
            mask_col_indices = observed_indices[1][perm_indices]
            artificial_missing_mask[mask_row_indices, mask_col_indices] = 0
            
            return artificial_missing_mask
    
    def __init__(
        self,
        data: Union[dict, str],
        return_X_ori: bool = False,
        return_y: bool = True,
        file_type: str = "hdf5",
        rate: float = 0.2,
        num_nodes: Optional[int] = None,
        normalize: bool = True,
        **kwargs
    ):
        """
        Parameters
        ----------
        data :
            The dataset for model input, should be a dictionary including keys as 'X' and 'y',
            or a path string locating a data file.
            If it is a dict, X should be array-like of shape [n_samples, sequence length, n_features],
            which is time-series data for input, and y should be array-like of shape [n_samples],
            which is classification labels of X.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include keys as 'X' and 'y'.
            
        return_X_ori :
            Whether to return the original X (without missing values).
            
        return_y :
            Whether to return labels in function __getitem__().
            
        file_type :
            The type of the given file if train_set and val_set are path strings.
            
        rate :
            The artificially missing rate, rate of the observed values which will be artificially masked.
            
        num_nodes :
            Number of nodes in the graph structure. If None, will be inferred from data.
            
        normalize :
            Whether to normalize the data.
            
        """
        super().__init__(
            data=data,
            return_X_ori=return_X_ori,
            return_X_pred=False,
            return_time_steps=False,
            return_y=return_y,
            file_type=file_type,
        )
        
        self.rate = rate
        
        self.num_nodes = num_nodes
        self.normalize = normalize
        
        # Initialize data processing
        self._process_data()
        
    def _process_data(self):
        """Process the loaded data for DiffODE model."""
        # Get data dimensions
        if isinstance(self.X, np.ndarray):
            n_samples, seq_len, n_features = self.X.shape
        else:
            # For file-based data, get shape from first sample
            if isinstance(self.data, str):  # File-based data
                sample = self._fetch_data_from_file(0)
                n_samples = len(self.file_handle[self.X_key])
                seq_len, n_features = sample["X"].shape
            else:  # Dictionary data but X is not numpy array (e.g., tensor)
                n_samples = len(self.X)
                seq_len, n_features = self.X[0].shape
            
        self.n_samples = n_samples
        self.seq_len = seq_len
        self.n_features = n_features
        
        # Set number of nodes if not specified
        if self.num_nodes is None:
            self.num_nodes = max(1, n_features)  # Use number of features as nodes
            
        # Compute normalization statistics if needed
        if self.normalize:
            self._compute_normalization_stats()
            
    def _compute_normalization_stats(self):
        """Compute mean and std for normalization."""
        if isinstance(self.X, np.ndarray):
            # For array data, compute stats directly
            valid_mask = ~np.isnan(self.X)
            self.mean = np.nanmean(self.X, axis=(0, 1), keepdims=True)
            self.std = np.nanstd(self.X, axis=(0, 1), keepdims=True)
            self.std = np.where(self.std == 0, 1.0, self.std)  # Avoid division by zero
        else:
            if isinstance(self.data, str):  # File-based data
                # For file data, compute stats from samples
                all_values = []
                for i in range(min(1000, self.n_samples)):  # Sample up to 1000 for efficiency
                    sample = self._fetch_data_from_file(i)
                    X = sample["X"]
                    valid_mask = ~np.isnan(X)
                    if np.any(valid_mask):
                        all_values.append(X[valid_mask])
                        
                if all_values:
                    all_values = np.concatenate(all_values)
                    self.mean = np.mean(all_values)
                    self.std = np.std(all_values)
                    if self.std == 0:
                        self.std = 1.0
                else:
                    self.mean = 0.0
                    self.std = 1.0
            else:  # Dictionary data with tensor X
                # Convert tensor to numpy for computation
                X_np = self.X.numpy() if hasattr(self.X, 'numpy') else np.array(self.X)
                valid_mask = ~np.isnan(X_np)
                self.mean = np.nanmean(X_np, axis=(0, 1), keepdims=True)
                self.std = np.nanstd(X_np, axis=(0, 1), keepdims=True)
                self.std = np.where(self.std == 0, 1.0, self.std)  # Avoid division by zero
                
    def _normalize_data(self, X):
        """Normalize data using computed statistics."""
        if self.normalize:
            return (X - self.mean) / self.std
        return X
        
    def _denormalize_data(self, X):
        """Denormalize data."""
        if self.normalize:
            return X * self.std + self.mean
        return X
        
    def _fetch_data_from_array(self, idx: int) -> dict:
        """Fetch data from array by index.
        
        Parameters
        ----------
        idx :
            The index of the sample to return.
            
        Returns
        -------
        sample :
            A dict contains
            
            - index: int tensor,
            - X: feature tensor,
            - missing_mask: mask tensor,
            - deltas: delta tensor,
            - timestamps: timestamp tensor,
            - X_ori: original feature tensor if return_X_ori is True,
            - y: label tensor if return_y is True.
        """
        X = self.X[idx]
        if hasattr(X, 'numpy'):  # PyTorch tensor
            X = X.numpy().astype("float32")
        else:  # numpy array
            X = X.astype("float32")
        
        # Handle missing values
        missing_mask = (~np.isnan(X)).astype("float32")
        
        # Fill missing values with zeros for now (will be handled by model)
        X_filled = np.nan_to_num(X, nan=0.0)
        
        # Normalize data
        X_normalized = self._normalize_data(X_filled)
        
        # Create timestamps (simple sequential timestamps)
        timestamps = np.arange(self.seq_len, dtype="float32")
        timestamps = np.tile(timestamps.reshape(-1, 1), (1, self.n_features))
        
        # Create deltas (time differences, set to 1.0 for regular intervals)
        deltas = np.ones_like(X_normalized, dtype="float32")
        
        # Apply artificial missing (if rate > 0)
        if self.rate > 0:
            artificial_missing_mask = self.gene_miss_mask(missing_mask)
            missing_mask = missing_mask * artificial_missing_mask
            X_normalized = X_normalized * missing_mask
            
        sample = {
            "index": torch.tensor(idx, dtype=torch.long),
            "X": torch.from_numpy(X_normalized),
            "missing_mask": torch.from_numpy(missing_mask),
            "deltas": torch.from_numpy(deltas),
            "timestamps": torch.from_numpy(timestamps),
        }
        
        # Add original X if requested
        if self.return_X_ori:
            sample["X_ori"] = torch.from_numpy(X.astype("float32"))
            
        # Add static features if available
        if hasattr(self, 'static') and self.static is not None:
            static_data = self.static[idx]
            if hasattr(static_data, 'numpy'):  # PyTorch tensor
                static_data = static_data.numpy().astype("float32")
            else:  # numpy array
                static_data = static_data.astype("float32")
            sample["static"] = torch.from_numpy(static_data)
            
        # Add label if requested
        if self.return_y:
            y_data = self.y[idx]
            if hasattr(y_data, 'item'):  # PyTorch tensor
                y_data = y_data.item()
            sample["y"] = torch.tensor(y_data, dtype=torch.long)
            
        return sample
        
    def _fetch_data_from_file(self, idx: int) -> dict:
        """Fetch data from file by index.
        
        Parameters
        ----------
        idx :
            The index of the sample to return.
            
        Returns
        -------
        sample :
            A dict contains
            
            - index: int tensor,
            - X: feature tensor,
            - missing_mask: mask tensor,
            - deltas: delta tensor,
            - timestamps: timestamp tensor,
            - X_ori: original feature tensor if return_X_ori is True,
            - y: label tensor if return_y is True.
        """
        if self.file_handle is None:
            self.file_handle = self._open_file_handle()
            
        X = self.file_handle[self.X_key][idx].astype("float32")
        
        # Handle missing values
        missing_mask = (~np.isnan(X)).astype("float32")
        
        # Fill missing values with zeros
        X_filled = np.nan_to_num(X, nan=0.0)
        
        # Normalize data
        X_normalized = self._normalize_data(X_filled)
        
        # Create timestamps
        seq_len, n_features = X.shape
        timestamps = np.arange(seq_len, dtype="float32")
        timestamps = np.tile(timestamps.reshape(-1, 1), (1, n_features))
        
        # Create deltas
        deltas = np.ones_like(X_normalized, dtype="float32")
        
        # Apply artificial missing
        if self.rate > 0:
            artificial_missing_mask = self.gene_miss_mask(missing_mask)
            missing_mask = missing_mask * artificial_missing_mask
            X_normalized = X_normalized * missing_mask
            
        sample = {
            "index": torch.tensor(idx, dtype=torch.long),
            "X": torch.from_numpy(X_normalized),
            "missing_mask": torch.from_numpy(missing_mask),
            "deltas": torch.from_numpy(deltas),
            "timestamps": torch.from_numpy(timestamps),
        }
        
        # Add original X if requested
        if self.return_X_ori:
            sample["X_ori"] = torch.from_numpy(X.astype("float32"))
            
        # Add static features if available
        if hasattr(self, 'static_key') and self.static_key in self.file_handle:
            sample["static"] = torch.from_numpy(
                self.file_handle[self.static_key][idx].astype("float32")
            )
            
        # Add label if requested
        if self.return_y:
            sample["y"] = torch.tensor(self.file_handle[self.y_key][idx], dtype=torch.long)
            
        return sample
        
    def get_data_info(self) -> dict:
        """Get information about the dataset.
        
        Returns
        -------
        info :
            A dictionary containing dataset information.
        """
        info = {
            "n_samples": self.n_samples,
            "seq_len": self.seq_len,
            "n_features": self.n_features,
            "num_nodes": self.num_nodes,
            "normalize": self.normalize,
        }
        
        if self.normalize:
            info["mean"] = self.mean
            info["std"] = self.std
            
        return info