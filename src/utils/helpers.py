import numpy as np
from sklearn.metrics import mean_squared_error
from pathlib import Path
import pint
from src.comsol_module.src.comsol_module import calculate_S_therm, caluclate_entropy_gen_number_isotherm
import pyvista as pv
from typing import Tuple, Literal, Any
import logging
import pandas as pd

ureg = pint.get_application_registry()

def mse(predictions :np.ndarray , targets: np.ndarray) -> np.floating[Any]:
    """Compute the Mean Squared Error (MSE) between predictions and targets.

    Args:
        predictions (np.ndarray): _description_
        targets (np.ndarray): _description_

    Returns:
        float: _description_
    """    
    return np.mean((predictions - targets)**2)    
    

def Q2_metric(test_snapshots : np.ndarray, test_predictions: np.ndarray) -> float:
    """Test

    Args:
        test_snapshots (np.ndarray): _description_
        test_predictions (np.ndarray): _description_

    Returns:
        float: _description_
    """
    Q2 = mean_squared_error(test_snapshots, test_predictions, multioutput='raw_values')  
    toReturnQ2 = np.average(Q2) 
    return float(toReturnQ2)


def R2_metric(training_snapshots  : np.ndarray, training_predictions  : np.ndarray) -> float:
    """ Training

    Args:
        training_snapshots (np.ndarray): _description_
        training_predictions (np.ndarray): _description_

    Returns:
        float: _description_
    """
    R2 = mean_squared_error(training_snapshots, training_predictions, multioutput='raw_values')  
    toShowR2 = np.average(R2)
    return float(toShowR2)


def calculate_thermal_entropy_generation(ref_mesh : pv.DataSet,
                                         data : np.ndarray,
                                         lambda_therm : pint.Quantity,
                                         t0: pint.Quantity,
                                         delta_T: pint.Quantity,
                                         bc : Literal['isotherm', 'isoflux'] = 'isotherm') -> Tuple[pint.Quantity, pint.Quantity]:  
    """Calculate thermal entropy generation.

    Args:
        ref_mesh (pv.DataSet): Reference mesh.
        data (np.ndarray): Must match n_points of ref_mesh.
        lambda_therm (pint.Quantity): Bulk thermal conductivity.
        t0 (pint.Quantity): Reference temperature.
        delta_T (pint.Quantity): Temperature difference.
        bc (Literal['isotherm', 'isoflux'], optional): Boundary condition. Defaults to 'isotherm'.

    Returns:
        Tuple[pint.Quantity]: (s0_total [W/(K)], entropy_number [-])

    """      
    ref_mesh.clear_data()
    ref_mesh.point_data["temp_field"] = data
    try:
        ref_mesh = ref_mesh.clean(progress_bar = False)
    except AttributeError as e:
        # vtk file does not support cleaning
        pass
    
    temp_grad = ref_mesh.compute_derivative("temp_field", preference = "point").point_data["gradient"] * ureg.kelvin / ureg.meter
    s0 = calculate_S_therm(lambda_therm,
                           t0,
                           temp_grad)
    
    ref_mesh.point_data["temp_field"] = s0.magnitude 
    integrated = ref_mesh.integrate_data()
    s0_total : pint.Quantity = integrated.point_data['temp_field'][0] * ureg.watt / ureg.kelvin
    
    match bc:
        case 'isotherm':
            # L = (ref_mesh.bounds.z_max - ref_mesh.bounds.z_min) * ureg.meter
            L = (ref_mesh.bounds[-1] - ref_mesh.bounds[-2]) * ureg.meter

            entropy_number : pint.Quantity = caluclate_entropy_gen_number_isotherm(s_total=s0_total,
                                                                L = L,
                                                                lambda_m=lambda_therm,
                                                                T_0 = t0,
                                                                V = ref_mesh.volume * ureg.meter**3,
                                                                delta_T=delta_T)
        case 'isoflux':
            raise NotImplementedError()
        
    assert entropy_number.check(['dimensionless']) # check for correct unit
    return s0_total, entropy_number


def setup_logger(is_console: bool, log_file: Path = None, level = logging.DEBUG) -> logging.Logger:
    """Generates logger object.

    Args:
        is_console (bool): Print to console.
        log_file (Path, optional): Log file path. Defaults to None.
        level (int, optional): Logging level. Defaults to logging.DEBUG.

    Returns:
        logging.Logger: Logger object.
    """    
    # Set up logging
    logger = logging.getLogger()
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)  # <--- Clear old handlers
    logger.setLevel(level)

    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(processName)s - %(levelname)s : %(message)s',  datefmt='%Y-%m-%d %H:%M:%S')

    # File handler to log to a file
    # Stream handler to log to the console
    if is_console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, mode = 'a')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        
def format_comsol_unit(unit : str) -> str:
    """Make unit in format for COMSOL "value[unit]" and replace ** exponent with ^.
    For example 'm**3/kg' to '[m^3/kg]'.

    Args:
        unit (str): Unit string from pint.Quntity.untits

    Returns:
        str: formatted unit
    """    
    return "[" + unit.replace("**", "^") + "]"



def flatten_snapshots_transient(snapshots : np.ndarray) -> np.ndarray:
    """Transform snapshots with shape (n_snaps, n_time, n_points) to (n_snaps * n_time, n_points) for transient NI_RB.

    Args:
        snapshots (np.ndarray): Snapshots.

    Returns:
        np.ndarray: Flattened snapshots.
    """    
    # building matrix with extracted time steps with shape (n_snaps * n_time, n_points) ordered by time
    n_snaps, n_time, n_points = snapshots.shape
    snapshots = snapshots.transpose(1, 0, 2).reshape(n_snaps * n_time, n_points)
    return snapshots



def modify_parameters(parameter_space, parameters: np.ndarray | pd.DataFrame, is_transient : bool = False) ->  np.ndarray | pd.DataFrame:
        '''
        Transform or delete certain columns according to the parameter_space.
        For example, the permeability is log10 transformed in certain parameter spaces.
        '''

        is_df = isinstance(parameters, pd.DataFrame)

            # Convert DataFrame to numpy for processing
        if is_df:
            dtypes = parameters.dtypes
            columns = parameters.columns
            data = np.array(parameters.pint.dequantify())
        else:
            data = parameters.copy()
            
        if is_transient:
            time_column = data[:, 0]
            data = data[:, 1:] # skip time column

        match parameter_space:
            case "VaryingTh" | "VaryingTh_phyiscalprecon" | "VaryingDelta_physicalprecon" | "VaryingDelta":
                pass
            case "Varyingkf":
                data[:, 0] = np.log10(data[:, 0])
            case "VaryingMultiple":
                data[:, :2] = np.log10(data[:, :2])
            case _:
                raise NotImplementedError()

        if is_transient:
            data = np.column_stack((time_column, data))

        # Convert back to DataFrame if original was a DataFrame
        if is_df:
            return pd.DataFrame(
                    {col: pd.Series(val, dtype = dtype) for (col, val, dtype) in zip(columns, data.T, dtypes)}
                )
        else:
            return data
        
        
def inverse_modify_parameters(parameter_space, parameters: np.ndarray | pd.DataFrame,  is_transient : bool = False) ->  np.ndarray | pd.DataFrame:
        '''
        Inverse transform or delete certain columns according to the parameter_space.
        '''

        is_df = isinstance(parameters, pd.DataFrame)

            # Convert DataFrame to numpy for processing
        if is_df:
            dtypes = parameters.dtypes
            columns = parameters.columns
            data = np.array(parameters.pint.dequantify())
        else:
            data = parameters.copy()

        if is_transient:
            time_column = data[:, 0]
            data = data[:, 1:] # skip time column

        match parameter_space:
            case "VaryingTh" | "VaryingTh_phyiscalprecon" | "VaryingDelta_physicalprecon" | "VaryingDelta":
                pass
            case "Varyingkf":
                data[:, 0] = 10**(data[:, 0])
            case "VaryingMultiple":
                data[:, :2] = 10**(data[:, :2])
            case _:
                raise NotImplementedError()

        if is_transient:
            data = np.column_stack((time_column, data))

        # Convert back to DataFrame if original was a DataFrame
        if is_df:
            return pd.DataFrame(
                    {col: pd.Series(val, dtype = dtype) for (col, val, dtype) in zip(columns, data.T, dtypes)}
                )
        else:
            return data
        
        
def extract_thermodynamical_parameters(param_df: pd.DataFrame) -> Tuple[pint.Quantity, pint.Quantity, pint.Quantity]:
    """Extract thermodynamical parameters from the given DataFrame.

    Args:
        param_df (pd.DataFrame): 'quantity_pint' as column and must contain rows:
            - host_phi
            - host_lambda
            - T_h
            - T_c

    Returns:
         Tuple[pint.Quantity]: lambda_therm bulk, t0, delta_T
    """    
    # config = read_config()
    config = {}
    config['lambda_f'] = 0.65 * ureg.watt / (ureg.meter * ureg.kelvin) # W/(m·K) --- hardcoded for now ---
    
    lambda_therm = (1 - param_df.loc['host_phi', "quantity_pint"]) * param_df.loc['host_lambda', "quantity_pint"] + \
                         param_df.loc['host_phi', "quantity_pint"] * config['lambda_f']
    t0      = 0.5 * (param_df.loc["T_h", "quantity_pint"] + param_df.loc["T_c", "quantity_pint"])
    delta_T = (param_df.loc['T_h', "quantity_pint"]  - param_df.loc["T_c", "quantity_pint"])

    return lambda_therm, t0, delta_T

