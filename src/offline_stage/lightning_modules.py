import lightning as L
from typing import List
from torch import nn
import torch
from .neural_network import NIRB_NN
import numpy as np
from torchmetrics import MeanAbsoluteError
import logging

class NirbModule(L.LightningModule):
    def __init__(self, n_inputs: int,
                 hidden_units: List[int],
                 n_outputs: int,
                 activation = nn.Sigmoid(),
                 learning_rate : float = 1e-3,
                 **kwargs):
        """Inherits from LightningModule, implements training, validation and test steps.

        Args:
            n_inputs (int): Number of neuron of input layer.
            hidden_units (List[int]): Neurons per hidden layer.
            n_outputs (int): Number of neurons of output layer. 
            activation (_type_, optional): Pytorch activation function. Defaults to nn.Sigmoid().
            learning_rate (float, optional): Defaults to 1e-3.
        """        
        super().__init__()
        self.save_hyperparameters(ignore=['activation'])
        self.learning_rate = learning_rate
        self.loss = nn.MSELoss()
        self.activation = activation
        self.model = NIRB_NN(n_inputs, hidden_units, n_outputs, self.activation)
        self.msa_metric = MeanAbsoluteError()
        self.log_kwargs = {}
        
        
    def forward(self, x):
        return self.model(x)
        
        
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        
        
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = self.loss(y_hat, y)
        metrics = {"train_loss": loss}
        self.log_dict(metrics, **self.log_kwargs)
        self.train_loss = loss
        return loss
    
    
    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)
        loss = self.loss(y_hat, y)
        
        metrics = {"test_loss": loss,
                   "test_msa" : self.msa_metric(y_hat, y),
                    }        
        self.log_dict(metrics, **self.log_kwargs)


    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.forward(x)        
        loss = self.loss(y_hat, y)  # loss(input, target)
        metrics = {"val_loss": loss}
        logging.debug(f"Validation Step batch size = {x.size()[0]}")
        self.log_dict(metrics, **self.log_kwargs)
    

def get_n_outputs(trained_model: NirbModule) -> int: 
    """Get the number of output features from the trained model.

    Args:
        trained_model (_type_): The trained model instance.

    Returns:
        int: Number of output features.
    """    
    last_linear = None
    for layer in trained_model.model.layers:
        if isinstance(layer, torch.nn.Linear):
            last_linear = layer

    if last_linear:
        return last_linear.out_features
    else:
        raise ValueError("No linear layer found in the model.")