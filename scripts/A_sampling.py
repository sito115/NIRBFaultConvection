"""
This script generates parameter samples for training and testing snapshots.
The parameter space is defined by adding multiple instances of the "Parameter" class.
Training samples are generated using hypercube sampling, while test samples use random sampling.
The resulting samples are saved to "training_samples.csv" and "test_samples.csv".
"""

import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pint  # noqa: F401
import pint_pandas
from pyDOE import lhs

sys.path.append(str(Path(__file__).parents[1]))
from src.sampling import Parameter


def main():
    ROOT = Path().cwd()
    N_TRAINING = 200
    N_TEST = 30
    pint_pandas.PintType.ureg.formatter.default_format = "#D~"

    ### DEFINE PARAMETERS
    parameters: List[Parameter] = []
    parameters.append(
        Parameter("fault_k_long", [1e-14, 1e-12], unit="m^2", is_log=True)
    )
    parameters.append(Parameter("host_k", [1e-17, 1e-15], unit="m^2", is_log=True))
    parameters.append(Parameter("T_h", [170, 220], unit="degC", is_log=False))
    parameters.append(Parameter("fault_phi", [1, 25], unit="%", is_log=False))
    parameters.append(Parameter("host_phi", [0.001, 15], unit="%", is_log=False))
    parameters.append(Parameter("fault_lambda", [2, 4], unit="W/(m*K)", is_log=False))
    parameters.append(Parameter("host_lambda", [2, 4], unit="W/(m*K)", is_log=False))

    units_dict = {param.name: f"pint[{param.unit}]" for param in parameters}

    ### GENERATE TRAINING SAMPLES (LHS)
    if N_TRAINING > 0:
        lhd = lhs(len(parameters), samples=N_TRAINING, criterion=None)  # "center")
        print(lhd)

        lhd_scaled = np.array(
            [param.scale_from_lhs(lhd[:, i]) for i, param in enumerate(parameters)]
        ).T
        print(lhd_scaled)

        df_training = pd.DataFrame(
            {
                key: pd.Series(array, dtype=value)
                for (key, value), array in zip(units_dict.items(), lhd_scaled.T)
            }
        )

        df_training = df_training.pint.to_base_units().pint.dequantify()
        new_cols = [
            (name, unit if unit.strip() else "dimensionless")
            for name, unit in df_training.columns
        ]
        df_training.columns = pd.MultiIndex.from_tuples(new_cols, names=[None, "unit"])
        df_training.to_csv(
            ROOT / "training_samples.csv", index=False, float_format="%.4e"
        )
        print(df_training)

    ### GENERATE TEST SAMPLES (RANDOM)
    if N_TEST > 0:
        random_samples = np.random.rand(N_TEST, len(parameters))
        random_samples_scaled = np.array(
            [
                param.scale_from_lhs(random_samples[:, i])
                for i, param in enumerate(parameters)
            ]
        ).T

        df_test = pd.DataFrame(
            {
                key: pd.Series(array, dtype=value)
                for (key, value), array in zip(
                    units_dict.items(), random_samples_scaled.T
                )
            }
        )
        df_test = df_test.pint.to_base_units().pint.dequantify()
        new_cols = [
            (
                name,
                unit if unit.strip() else "dimensionless",
            )  # pint_pandas.pint_array.NO_UNIT)
            for name, unit in df_test.columns
        ]
        df_test.columns = pd.MultiIndex.from_tuples(new_cols, names=[None, "unit"])
        df_test.to_csv(ROOT / "test_samples.csv", index=False, float_format="%.4e")
        print(df_test)


if __name__ == "__main__":
    main()
