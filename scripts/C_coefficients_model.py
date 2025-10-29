"""
Define a neural network (NN) to predict the coefficient for each basis function from "D_pod.py".
The input are the respective parameters from A_sampling.py 
The training and test outputs (coefficients for basis functions) are computed in the NirbDataModule class.
Everything for the definition of the NN is defined in the NirbModule(L.LightningModule) class.
"""
import lightning as L
from torch import nn
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch import seed_everything
import numpy as np
from pathlib import Path
from typing import List, cast
import sys
import logging
sys.path.append(str(Path(__file__).parents[1]))
from src.pod import Normalizer, Standardizer, MeanNormalizer, MinMaxNormalizer
from src.offline_stage import NirbDataModule, DataDrivenDataModule, NirbModule
from src.utils import (load_pint_data,
                       setup_logger, 
                       modify_parameters)


def main():
    seed_everything(42) 
    #### USER INPUTS ####
    K_BEST_TRIALS = 2 # save checkpoints of k best trials based on validation loss
    N_DEVICES = 1     # number of devices (GPUs/TPUs/CPUs) to use
    N_EPOCHS = 20_000 # maximum number of epochs to train
    FIELD_NAME : str = "Temperature" # "Temperature" or "Entropy"
    PARAMETER_SPACE : str = "VaryingTh" # subfolder name of data/
    threshold_percent : float = 99.9999
    BATCH_SIZE : int =126
    LR: float = 5.66e-4
    SCALER_SNAPSHOT : Normalizer= MeanNormalizer()
    SCALER_FEATURES : Normalizer= Standardizer()
    HIDDEN_LAYERS : List[int]= [36, 258, 218, 164, 150, 156]
    activation_fn = nn.Sigmoid()
    IS_DATA_DRIVEN : bool = False # True if data-driven model, False if NI-RB
    #### END USER INPUTS ####
    
    ACCURACY=1-threshold_percent/100 
    ROOT = Path(__file__).parents[1]
    assert ROOT.exists(), f"Not found: {ROOT}"
    
    assert PARAMETER_SPACE in [subfolder.name for subfolder in (ROOT / "data").iterdir() if subfolder.is_dir()], \
    f"Unknown parameter space: {PARAMETER_SPACE}"
    
    data_folder = ROOT / "data" / PARAMETER_SPACE
    assert data_folder.exists(), f"Not found: {data_folder}"

    train_param_path = data_folder / "Parameters" / "training_samples.csv"
    test_param_path = data_folder / "Parameters" / "test_samples.csv"

    match FIELD_NAME:
        case "Temperature":
            file_name = "Temperature.npy"
        case "Entropy":
            file_name = "entropy_gen_per_vol_thermal_log10.npy"
        case _:
            raise ValueError(f"Unknown field name: {FIELD_NAME}")

    training_snapshots = np.load(data_folder / "Snapshots" / f"Training_{file_name}")[:, -1, :]
    test_snapshots     = np.load(data_folder / "Snapshots" / f"Test_{file_name}")[:, -1, :]
        
    basis_functions     = np.load(data_folder / f"BasisFunctions{FIELD_NAME}" / (f"basis_fts_matrix_{ACCURACY:.1e}" + str(SCALER_SNAPSHOT) + ".npy") )
    training_parameters = load_pint_data(train_param_path, is_numpy = True)
    test_parameters     = load_pint_data(test_param_path, is_numpy = True)
    
    training_parameters = cast(np.ndarray, modify_parameters(PARAMETER_SPACE, training_parameters))
    test_parameters     = cast(np.ndarray, modify_parameters(PARAMETER_SPACE, test_parameters))
    
    assert len(training_snapshots) == len(training_parameters)

    if not IS_DATA_DRIVEN: # NIRB
        data_module = NirbDataModule(
            basis_func_mtrx=basis_functions,
            training_snaps=training_snapshots,
            training_param=training_parameters,
            test_param=test_parameters,
            test_snaps=test_snapshots,
            val_param=test_parameters,
            val_snaps=test_snapshots,
            batch_size=BATCH_SIZE,
            normalizer =SCALER_SNAPSHOT,
            standardizer_features=SCALER_FEATURES
        )
        n_inputs = training_parameters.shape[1]
        n_outputs = basis_functions.shape[0] 
    else: # NN
        data_module = DataDrivenDataModule(
            training_snaps=training_snapshots,
            training_param=training_parameters,
            test_param=test_parameters,
            test_snaps=test_snapshots,
            val_param=test_parameters,
            val_snaps=test_snapshots,
            batch_size=BATCH_SIZE,
            normalizer_output =SCALER_SNAPSHOT,
            standardizer_features=SCALER_FEATURES
        )
        n_inputs = training_parameters.shape[1]
        n_outputs = training_snapshots.shape[1] 

        
    model = NirbModule(n_inputs,
                    HIDDEN_LAYERS,
                    n_outputs,
                    activation=activation_fn,
                    learning_rate=LR,
                    batch_size=BATCH_SIZE,
                    scaler_features=str(SCALER_FEATURES),
                    scaler_outputs =str(SCALER_SNAPSHOT),
                    )
        
    log_kwargs = {}
    log_kwargs['on_epoch'] = True
    if N_DEVICES > 1:
        log_kwargs['sync_dist'] = True
    model.log_kwargs = log_kwargs

    logger_dir_name = f"nn_logs_{ACCURACY:.1e}{SCALER_SNAPSHOT}{SCALER_FEATURES}"
    logger = TensorBoardLogger(data_folder / f"TensorBoardLogs{FIELD_NAME}", name=logger_dir_name)
    
    model_ckpt = ModelCheckpoint(
        monitor = "val_loss",
        save_last=True,
        save_top_k=K_BEST_TRIALS,
        mode="min",
        filename = "{epoch:02d}-{step:02d}-{val_loss:.2f}",
        every_n_train_steps = 1000
    )
 
    trainer = L.Trainer(max_epochs=N_EPOCHS,
                        logger=logger,
                        callbacks=[model_ckpt],
                        strategy='auto',
                        enable_progress_bar=False,
                        devices=N_DEVICES,
                        accelerator= "cpu", #'mps',
                        log_every_n_steps = BATCH_SIZE,
                        profiler=None,
                        )
    
    trainer.fit(model=model,
                train_dataloaders=data_module.train_dataloader(shuffle = True, num_workers = N_DEVICES , persistent_workers = True ),
                val_dataloaders=data_module.validation_dataloader(shuffle = False, num_workers = N_DEVICES, persistent_workers=True),
                ) 
    
    results = trainer.test(model=model,
                           dataloaders=data_module.test_dataloader())
    print(results)
    checkpoint_folder = data_folder / f"TensorBoardLogs{FIELD_NAME}" / logger_dir_name
    print(f'The checkpoints are saved in {checkpoint_folder}.')
    print('The following checkpoints were saved:')
    for i, ckpt_path in enumerate((checkpoint_folder / f"version_{logger.version}").rglob('*.ckpt')):
        print(f"\t{i}: {ckpt_path}")
    print('Please copy a checkpoint path into D_online_stage.ipynb.')

if __name__ == "__main__":
    setup_logger(is_console=True, level=logging.INFO)
    main()