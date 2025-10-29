from pydantic import  field_validator
from pydantic.dataclasses import dataclass
from typing import Optional
import numpy as np  
from pathlib import Path
from typing import Union
from enum import StrEnum
import pyvista as pv
import logging
from tqdm import tqdm
from .helper import (ensure_pathlib_path,
                    read_comsol_fields)
from .entropy import (calculate_S_therm,
                      calculate_S_visc)


class ComsolKeyNames(StrEnum):
    "Temperature_@_t={key}"
    T = 'Temperature' 
    T_grad_x = 'Temperature_gradient,_x-component'
    T_grad_y = 'Temperature_gradient,_y-component'
    T_grad_z = 'Temperature_gradient,_z-component'
    T_grad_L2 = 'Temperature_gradient_magnitude'
    darcy_x = 'Total_Darcy_velocity_field,_x-component'
    darcy_y = 'Total_Darcy_velocity_field,_y-component'
    darcy_z = 'Total_Darcy_velocity_field,_z-component',
    darcy_total = 'Total_Darcy_velocity_magnitude'
    s_total = 'Total_Entropy Production Rate_W/(K*m^3*s)'
    s_therm = 'Thermal_Entropy Production Rate'
    s_visc = 'Viscous_Entropy Production Rate_W/(K*m^3*s)'
    s_therm_L2 = 'L2_Thermal_Entropy Production Rate_W/(K*m^3*s)'


@dataclass
class COMSOL_VTU():
    """Class to read exported simulation files from COMSOL.

    Attributes:
        mesh (pv.DataSet): _description_
        times (dict(str:float)): Sorted dictionary of exported times. The key corresponds to the exact string in the field name.
        exported fields (list(str)): All exported field names.
    """    
    
    vtu_path: Union[Path, str]
    name : Optional[str] = ''
    vtu_pattern =  '{}_@_t={}'                # container for finding values in pyvista.DataSet
    is_clean_mesh : bool  = True 

    class Config:
        arbitrary_types_allowed = True # for numpy etc
    
    @field_validator("vtu_path")
    @classmethod
    def check_path_exists(cls, vtu_path: Union[Path, str]) -> Path:#
        vtu_path = ensure_pathlib_path(vtu_path)
        if not vtu_path.exists():
            raise ValueError(f'Given path does not exist: {vtu_path}.')
        return vtu_path
    
    def __post_init__(self):
        logging.debug('Reading vtu file...')
        self.mesh = pv.read(self.vtu_path)
        if self.is_clean_mesh:
            self.mesh = self.mesh.clean()
        logging.debug('Finished')
        self.exported_fields, self.times, self.add_vars_dict = read_comsol_fields(self.mesh)

    def info(self):
        print(f'{self.vtu_path=}')
        print(f'{len(self.times)} timesteps from {min(self.times.values()):.3e} s to {max(self.times.values()):.3e} s')
        print(f'{self.mesh.bounds=}')
        print('Availabe fields in vtu dataset:')
        for idx, field in enumerate(sorted(self.exported_fields), start=1):
            print('\t %d: %s' % (idx, field))
        

    def get_point_values(self, field_name: str) -> np.ndarray:
        """_summary_

        Args:
            field_name (str): _description_

        Returns:
            np.ndarray: _description_
        """
        return self.mesh.point_data[field_name]
    
    
    def unify_field(self, field_name:str) -> None:
        """Merge all entries from COMSOL into on field.
        Useful for quantities that do not change over time to save memory.

        Args:
            field_name (str): 
        """        
        self.mesh.point_data[field_name] = self.mesh.point_data[self.vtu_pattern.format(field_name, list(self.times.keys())[0])]
        for key in tqdm(self.times.keys(), f"Removing redundant fields '{field_name}'"):
            self.mesh.point_data.remove(self.vtu_pattern.format(field_name, key))
    
    def format_field(self, field_name: str, time: Union[str, float, int]) -> str:
        """

        Args:
            field_name (str): Must be in self.exported_fields
            time (Union[str, float, int]): Can be a string "1E13", a float 1E13 or the integer index of time series.

        Returns:
            str: Returns formatted field name for fields exported via COMSOL ("field_name_@_time").
        """        
        # assert field_name in self.exported_fields
        if isinstance(time, str):
            assert time in self.times.keys()
        if isinstance(time, float):
            time = min(self.times, key=lambda k: abs(self.times[k] - time))
        if isinstance(time, int):
            assert time <= len(self.times)
            time = list(self.times.keys())[time]
        return self.vtu_pattern.format(field_name, time)
    
    
    def get_array(self, field: ComsolKeyNames, is_cell_data : bool = False) -> np.ndarray:
        """Return numpy matrix of given field name (N_TIME_STEP x N_POINTS)

        Args:
            field (ComsolKeyNames): field_name
            is_cell_data (bool, optional): Return cell or point data . Defaults to False.

        Returns:
            np.ndarray: 
        """
        assert field in self.exported_fields, f"{field} not found."
        if is_cell_data:
            cell_mesh = self.mesh.point_data_to_cell_data() 
            return np.array([cell_mesh[self.format_field(field, key)] for key in self.times.keys()])        
        return np.array([self.mesh.point_data[self.format_field(field, key)] for key in self.times.keys()])
            
            
    def calculate_total_entropy_per_vol(self,
                                        model_data: dict,
                                        time_steps: Union[list[int],int] = None,
                                        is_return_as_integration: bool = True) -> np.ndarray:
        """_summary_

        Args:
            model_data (ModelData): required_model_keys = ['lambda_m', 'T0', 'mu0', 'k_m']
            time_steps (Union[list[int],int]): zero-indexed!

        Returns:
            np.ndarray: [N x 2] Entropy (therm, visc) in  W/(K * s)
        """
        # Default to all time steps if none provided
        if time_steps is None:
            time_steps = np.arange(len(self.times))
        
         # Ensure time_steps is a list
        if isinstance(time_steps, int):
            time_steps = [time_steps]
        
        required_model_keys = ['lambda_m', 'T0', 'mu0', 'k_m']
        missing = [k for k in required_model_keys if k not in model_data]
        if missing:
            logging.debug("Missing keys in 'model_data':", missing)
        
        # Extract time keys for the selected time steps
        time_keys = [list(self.times.keys())[i] for i in time_steps]
        
        # convert to cell data to match cell areas for Integration
        temp_mesh = self.mesh.copy() 
        temp_mesh.clear_data()
        
        # Initialize array for storing integrated entropy values (thermal, viscous)

        if is_return_as_integration:
            entropy = np.zeros((len(time_steps), 2))
        else:
            entropy = np.zeros((len(time_steps), self.mesh.n_points, 2))
    
        for idx, time_key in enumerate(time_keys):
            logging.debug(f'Time {time_key}')
            
            deriv = self.mesh.compute_derivative(scalars=self.format_field(ComsolKeyNames.T.value,time_key), preference = 'point')
            temp_gradient = deriv.point_data['gradient']
            # Retrieve Darcy velocities with default handling
        
            s_therm = calculate_S_therm(model_data['lambda_m'] , model_data['T0'] , temp_gradient)
            try:
                s_visc  = calculate_S_visc(model_data['mu0'], model_data['k_m'], model_data['T0'] , self.get_point_values(ComsolKeyNames.darcy_total.value, time_key))
            except KeyError:
                # logging.debug(f"Field '{ComsolKeyNames.darcy_total.value}' not found in exported fields. Returning zero viscous entropy.")
                s_visc = np.zeros_like(s_therm)
            
            if is_return_as_integration:
                temp_mesh.point_data['s_therm'] = s_therm
                temp_mesh.point_data['s_visc'] = s_visc
                integrated = temp_mesh.integrate_data()
                entropy[idx, 0] = integrated.point_data['s_therm'][0]
                entropy[idx, 1] = integrated.point_data['s_visc'][0]
            else:
                entropy[idx, :, 0] = s_therm
                entropy[idx, :, 1] = s_visc
            
        return entropy
    
  
            
    def delete_field(self, field_name: str):
        assert field_name in self.exported_fields
        for time_key in self.times.keys():
            temp_field_name = self.format_field(field_name, time_key)
            self.mesh.point_data.remove(temp_field_name)
        self.exported_fields.remove(field_name)
        
        
        
            

        
if __name__ == '__main__':
    
    # Set up basic configuration for logging
    logging.basicConfig(
    level=logging.DEBUG,               # Set the lowest level of logging to capture
    format='%(asctime)s - %(levelname)s - %(message)s',  # Define the format of log messages
    )
    
