import numpy as np
from typing import Optional
from src.pod.normalizer import Normalizer
from torch.utils.data import TensorDataset, DataLoader
import torch
import logging

class NirbDataModule():
    def __init__(self,
                 basis_func_mtrx : np.ndarray,
                 training_snaps: np.ndarray,
                 training_param: np.ndarray,
                 normalizer : Optional[Normalizer],
                 standardizer_features : Optional[Normalizer],
                 batch_size: int,
                 test_snaps: Optional[np.ndarray] = None,
                 test_param: Optional[np.ndarray] = None,
                 val_snaps: Optional[np.ndarray] = None,
                 val_param: Optional[np.ndarray] = None,
                 auto_process : bool = True):
        """Data Module for NIRB.

        Args:
            basis_func_mtrx (np.ndarray): Basis Functions (n_basis, n_points)
            training_snaps (np.ndarray): Training Snapshots (n_snaps, n_points) or (n_snaps * n_time, n_points) for transient.
            training_param (np.ndarray): Training Parameters (n_snaps, n_parameters) or (n_snaps * n_time, n_parameters) for transient.
            normalizer (Normalizer): Normalizer for Snapshots.
            standardizer_features (Normalizer): Standardizer for Features.
            batch_size (int): Batch Size.
            test_snaps (np.ndarray, optional): Test Snapshots. Defaults to None.
            test_param (np.ndarray, optional): Test Parameters. Defaults to None.
            val_snaps (np.ndarray, optional): Validation Snapshots. Defaults to None.
            val_param (np.ndarray, optional): Validation Parameters. Defaults to None.
            auto_process (bool, optional): Flag to compute reduced coefficients for training after initialisation of the class. Defaults to True.
        """        

        self.basis_func_mtrx = basis_func_mtrx 
        self.training_snaps = training_snaps 
        self.training_param = training_param 
        self.test_snaps = test_snaps 
        self.test_param = test_param 
        self.val_snaps = val_snaps
        self.val_param = val_param
        self.batch_size = batch_size 

        self.standardizer = standardizer_features
        self.scale_features()
        
        self.normalizer = normalizer
        self.scale_outputs()    

        if auto_process:
            assert basis_func_mtrx.shape[1] == training_snaps.shape[1]
            assert training_snaps.shape[0] == training_param.shape[0]
            self.compute_coefficients()
            self.setup_tensor_datasets()

    def scale_features(self) -> None:
        if self.standardizer is None:
            self.training_param_scaled = self.training_param
            if self.test_param is not None:
                self.test_param_scaled = self.test_param
            if self.val_param is not None:
                self.val_param_scaled = self.val_param
            logging.debug("Did not scale features")
            return
    
        self.training_param_scaled = self.standardizer.normalize(self.training_param)
        if self.test_param is not None:
            self.test_param_scaled = self.standardizer.normalize_reuse_param(self.test_param)
        if self.val_param is not None:
            self.val_param_scaled = self.standardizer.normalize_reuse_param(self.val_param)
        logging.debug(f"Scaled features with {self.standardizer}")

            
    def scale_outputs(self) -> None:
        if self.normalizer is None:
            self.training_snaps_scaled = self.training_snaps 
            if self.test_snaps is not None:
                self.test_snaps_scaled = self.test_snaps
            if self.val_snaps is not None:
                self.val_snaps_scaled = self.val_snaps
            logging.debug("Did not scale outputs")
            return
            
        self.training_snaps_scaled = self.normalizer.normalize(self.training_snaps)
        if self.test_snaps is not None:
            self.test_snaps_scaled = self.normalizer.normalize_reuse_param(self.test_snaps)
        if self.val_snaps is not None:
            self.val_snaps_scaled = self.normalizer.normalize_reuse_param(self.val_snaps)
        logging.debug(f"Scaledf outputs with {self.normalizer}")
    
        
    def compute_coefficients(self) -> None:
        """Calculcates the coefficients (output of NN) for training and test.
        """        

        self.training_coeff = np.matmul(self.basis_func_mtrx, self.training_snaps_scaled.T).T
        
        if self.test_snaps is not None and self.test_param is not None:
            self.test_coeff = np.matmul(self.basis_func_mtrx, self.test_snaps_scaled.T).T

        if self.val_snaps is not None and self.val_param is not None:
            self.val_coeff = np.matmul(self.basis_func_mtrx, self.val_snaps_scaled.T).T
            
            
    def setup_tensor_datasets(self) -> None:
        """Generates TensorDatasets for Training and Test.
        """        
        self.dataset_train = TensorDataset(torch.from_numpy(self.training_param_scaled.astype(np.float32)),
                                           torch.from_numpy(self.training_coeff.astype(np.float32)))
            
        if self.test_snaps is not None and self.test_param is not None:
            self.dataset_test = TensorDataset(torch.from_numpy(self.test_param_scaled.astype(np.float32)),
                                              torch.from_numpy(self.test_coeff.astype(np.float32)))
            
        if self.val_snaps is not None and self.val_param is not None:
            self.dataset_val = TensorDataset(torch.from_numpy(self.val_param_scaled.astype(np.float32)),
                                             torch.from_numpy(self.val_coeff.astype(np.float32)))
    

    def train_dataloader(self, **kwargs) -> DataLoader:
        return DataLoader(self.dataset_train,
                          batch_size=self.batch_size,
                          **kwargs)


    def test_dataloader(self, **kwargs) -> DataLoader:
        return DataLoader(self.dataset_test,
                          batch_size=len(self.dataset_test),  # All in one batch
                          **kwargs)
        
        
    def validation_dataloader(self, **kwargs) -> DataLoader:      
        return DataLoader(self.dataset_val,
                          batch_size=len(self.dataset_val), # All in one batch
                          **kwargs)


class DataDrivenDataModule():
    def __init__(self,
                 training_snaps: np.ndarray,
                 training_param: np.ndarray,
                 normalizer_output : Optional[Normalizer],
                 standardizer_features : Optional[Normalizer],
                 batch_size: int,
                 test_snaps: Optional[np.ndarray] = None,
                 test_param: Optional[np.ndarray] = None,
                 val_snaps: Optional[np.ndarray] = None,
                 val_param: Optional[np.ndarray] = None):
        """Data Module for data-driven surrogate modeling (neural network).

        Args:
            training_snaps (np.ndarray): Training Snapshots (n_snaps, n_points) or (n_snaps * n_time, n_points) for transient.
            training_param (np.ndarray): Training Parameters (n_snaps, n_parameters) or (n_snaps * n_time, n_parameters) for transient.
            normalizer_output (Normalizer): Normalizer for Snapshots.
            standardizer_features (Normalizer): Standardizer for Features.
            batch_size (int): Batch Size.
            test_snaps (np.ndarray, optional): Test Snapshots. Defaults to None.
            test_param (np.ndarray, optional): Test Parameters. Defaults to None.
            val_snaps (np.ndarray, optional): Validation Snapshots. Defaults to None.
            val_param (np.ndarray, optional): Validation Parameters. Defaults to None.
        """

        
        self.training_snaps = training_snaps 
        self.training_param = training_param 
        self.test_snaps = test_snaps 
        self.test_param = test_param 
        self.val_snaps = val_snaps
        self.val_param = val_param
        self.batch_size = batch_size 

        self.standardizer = standardizer_features
        self.scale_features()
        
        self.normalizer_output = normalizer_output
        self.scale_outputs()    

        assert training_snaps.shape[0] == training_param.shape[0]
        self.setup_tensor_datasets()

    def scale_features(self) -> None:
        if self.standardizer is None:
            self.training_param_scaled = self.training_param
            if self.test_param is not None:
                self.test_param_scaled = self.test_param
            if self.val_param is not None:
                self.val_param_scaled = self.val_param
            logging.debug("Did not scale features")
            return
    
        self.training_param_scaled = self.standardizer.normalize(self.training_param)
        if self.test_param is not None:
            self.test_param_scaled = self.standardizer.normalize_reuse_param(self.test_param)
        if self.val_param is not None:
            self.val_param_scaled = self.standardizer.normalize_reuse_param(self.val_param)
        logging.debug(f"Scaled features with {self.standardizer}")

            
    def scale_outputs(self) -> None:
        if self.normalizer_output is None:
            self.training_snaps_scaled = self.training_snaps 
            if self.test_snaps is not None:
                self.test_snaps_scaled = self.test_snaps
            if self.val_snaps is not None:
                self.val_snaps_scaled = self.val_snaps
            logging.debug("Did not scale outputs")
            return
            
        self.training_snaps_scaled = self.normalizer_output.normalize(self.training_snaps)
        if self.test_snaps is not None:
            self.test_snaps_scaled = self.normalizer_output.normalize_reuse_param(self.test_snaps)
        if self.val_snaps is not None:
            self.val_snaps_scaled = self.normalizer_output.normalize_reuse_param(self.val_snaps)
        logging.debug(f"Scaledf outputs with {self.normalizer_output}")
    
        
    def setup_tensor_datasets(self) -> None:
        """Generates TensorDatasets for Training and Test.
        """        
        self.dataset_train = TensorDataset(torch.from_numpy(self.training_param_scaled.astype(np.float32)),
                                           torch.from_numpy(self.training_snaps_scaled.astype(np.float32)))
            
        if self.test_snaps is not None and self.test_param is not None:
            self.dataset_test = TensorDataset(torch.from_numpy(self.test_param_scaled.astype(np.float32)),
                                              torch.from_numpy(self.test_snaps_scaled.astype(np.float32)))
            
        if self.val_snaps is not None and self.val_param is not None:
            self.dataset_val = TensorDataset(torch.from_numpy(self.val_param_scaled.astype(np.float32)),
                                             torch.from_numpy(self.val_snaps_scaled.astype(np.float32)))
    

    def train_dataloader(self, **kwargs) -> DataLoader:
        return DataLoader(self.dataset_train,
                          batch_size=self.batch_size,
                          **kwargs)


    def test_dataloader(self, **kwargs) -> DataLoader:
        return DataLoader(self.dataset_test,
                          batch_size=len(self.dataset_test),  # All in one batch
                          **kwargs)
        
        
    def validation_dataloader(self, **kwargs) -> DataLoader:      
        return DataLoader(self.dataset_val,
                          batch_size=len(self.dataset_val), # All in one batch
                          **kwargs)
