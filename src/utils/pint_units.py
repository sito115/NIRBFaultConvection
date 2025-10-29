
from pathlib import Path
import pandas as pd
import pint_pandas 
import pint
import numpy as np
from typing import Union

# DEFINE unit registry that will be imported from here on with ureg.GetApplicationRegistry()
# The UnitRegistry is never created twice within one project.
ureg = pint.UnitRegistry()
ureg.define('radian = [angle] = rad')  # Fix the missing 'rad' (from COMSOL)
PREFERRED_UNITS = {
ureg.Quantity(1, 'degC').dimensionality: 'degC',
ureg.Quantity(1, 'bar').dimensionality: 'bar',
}
# Register globally for pint-pandas
pint_pandas.PintType.ureg = ureg
pint.set_application_registry(ureg)

def convert_df_to_preferred_unit(df: pd.DataFrame) -> pd.DataFrame:
    """Convert units pint_pandas dataframe to PREFERRED_UNITS.

    Args:
        df (pd.DataFrame): 

    Returns:
        pd.DataFrame: 
    """    
    for col in df.columns:
        if 'rad' in str(df[col].pint.units):
            df[col] = df[col].pint.to('degree')
        if df[col].pint.dimensionality in PREFERRED_UNITS:
            unit = PREFERRED_UNITS[df[col].pint.dimensionality]
            df[col] = df[col].pint.to(unit)
    return df


def load_pint_data(path: Path, is_numpy = False, **kwargs) -> Union[pd.DataFrame, np.ndarray]:
    """Load csv that has parameter names in the first row and units in the second row.


    Args:
        path (Path): csv-file
        is_numpy (bool, optional): Return dataframe or numpy array. Defaults to False.

    Returns:
        Union[pd.DataFrame, np.ndarray]:
    """    
    header = kwargs.pop("header", [0, 1])
    level = kwargs.pop("level", -1)
    training_param = pd.read_csv(path, header=header)
    training_param =  training_param.pint.quantify(level = level)
    if is_numpy:
        return training_param.pint.dequantify().to_numpy()
    return training_param


def convert_to_preferred_unit(q: pint.Quantity) -> pint.Quantity:
    """Convert a pint.Quantity to its preferred unit.

    Args:
        q (pint.Quantity): The quantity to convert.

    Returns:
        pint.Quantity: The converted quantity.
    """    
    unit = PREFERRED_UNITS.get(q.dimensionality, q.units)
    try:
        q = q.to(unit)
    except pint.errors.UndefinedUnitError:
        pass  # Skip if conversion fails
    return q


def format_quantity(q: pint.Quantity, number_format: str = '.2e') -> str:
    """Display a pint.Quanitity as string in "value unit" format.
    Additionally, preferred units are inserted. Useful for displaying quantities.

    Args:
        q (pint.Quantity): 

    Returns:
        str: e.g. "2.02e01 K"
    """    
    q = convert_to_preferred_unit(q)
    return f"{format(q.magnitude, number_format)} {q.units:~P}"


def safe_parse_quantity(s):
    """Convert string quantities in Dataframe to pint quantities.

    Args:
        s (str): String quantity, e.g. "0.2 m*m"
                
    Rises:
        Exception: If string cannot be parsed.

    Returns:
        pint.Quantity: pint quantity
    """    
    try:
        return ureg(s)
    except Exception:
        return np.nan
    
    