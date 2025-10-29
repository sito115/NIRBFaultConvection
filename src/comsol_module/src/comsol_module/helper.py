import numpy as np
import pyvista as pv
from typing import Optional, Union, List
from pydantic import BaseModel
from pathlib import Path

def calculate_normal(dip: float, strike: float) -> np.ndarray:
    """_summary_

    Args:
        dip (float): deg
        strike (float): deg

    Returns:
        tuple[float]: (x_normal, y_normal, z_normal)
    """
    dip    = np.deg2rad(dip)
    strike = np.deg2rad(strike)
    x_normal = -np.sin(dip)*np.sin(strike) 
    y_normal =  np.sin(dip)*np.cos(strike)
    z_normal = -np.cos(dip)
    return np.array([x_normal, y_normal, z_normal])
    

class ModelData(BaseModel):
    alpha: Optional[float] = None
    rho0: Optional[float] = None
    c_f: Optional[float] = None
    T_c: Optional[float] = None
    T_h: Optional[float] = None
    H: Optional[float] = None
    mu0: Optional[float] = None
    lambda_m: Optional[float] = None  # Allow lambda_m to be a part of the model for easy access after calculation
    k_m: Optional[Union[float, np.ndarray]] = None 
    
    class Config:
        arbitrary_types_allowed = True  # Allow arbitrary types like np.ndarray
    
    
    def calculate_lambda_m(self, lambda_f, lambda_s, phi) -> float:
        """ 
        Calculate the effective thermal conductivity of the porous medium (lambda_m).

        Args:
            lambda_f (float): Thermal conductivity of the fluid [W/mK].
            lambda_s (float): Thermal conductivity of the solid phase [W/mK].
            phi (float): Porosity of the material [-].

        Returns:
            float: Effective thermal conductivity of the porous medium [W/mK].

        """
        self.lambda_m = phi * lambda_f + (1 - phi) * lambda_s
        
        return self.lambda_m
    
    def calculate_T0(self) -> float:
        return 0.5 * (self.T_c + self.T_h) 


def ensure_pathlib_path(path: Union[str,Path, List]) -> Union[List[Path], Path]:
    if isinstance(path, List):
        return [Path(v) if not isinstance(v, Path) else v for v in path]
    else:
        return Path(path) if isinstance(path, str) else path


def read_comsol_fields(mesh:pv.DataSet) -> tuple[list[str], dict[str, float], list[dict]]:
    """Field names in COMSOL are FIELDNAME_@_tTIME.

    Args:
        mesh (pv.DataSet): 
        field_pattern (_type_): regex to find field names in pyvista dataset,
                               
        time_pattern (_type_): regex to find time in pyvista dataset,

    Returns:
        tuple[pv.DataSet,list[str], dict[str, float]]: _description_
    """    

    times = []
    add_vars_dict = []
    exported_fields = []
    for key in mesh.point_data.keys():
        name, vars_str = key.split("_@_") 

        vars_list = vars_str.split(",")
        vars_dict = {}
        for var in vars_list:
            if "=" in var:
                key_val, val = var.split("=")
                if key_val != "t":
                    vars_dict[key_val.strip().lstrip("_")] = float(val.strip())       
                else:
                    vars_dict[key_val.strip().lstrip("_")] = val.strip()

                
        time = vars_dict.pop("t", None)
        times.append(time)
        add_vars_dict.append(vars_dict)
        exported_fields.append(name)
    
    exported_fields : list[str] = list(set(exported_fields)) 
    # Sort the times and map them back to the original string values
    # assure that it is a field from COMSOL (usually contains an @)
    times : dict[str:float]= {str(val): float(val) for val in sorted(np.unique(times), key=float)}  # Sort by float value
    return (exported_fields, times, add_vars_dict)  