"""
This script performs Proper Orthogonal Decomposition (POD).
A key parameter is the threshold_percent variable, which sets the energy threshold, determining the number of basis functions.
The script exports the basis functions, the energy of each basis function.
"""

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parents[1]))
from src.pod import POD, MeanNormalizer, Normalizer
from src.utils import setup_logger


def main():
    # USER INPUTS
    PARAMETER_SPACE: str = "VaryingTh"
    threshold_percent: float = 99.9999
    FIELD_NAME: str = "Temperature"  # "Entropy" or "Temperature"
    scaler: Normalizer = MeanNormalizer()  # MinMaxNormalizer() or MeanNormalizer()
    # END USER INPUTS

    ACCURACY = 1 - threshold_percent / 100
    ROOT = Path(__file__).parents[1]
    assert ROOT.exists(), f"Not found: {ROOT}"
    assert PARAMETER_SPACE in [
        subfolder.name for subfolder in (ROOT / "data").iterdir() if subfolder.is_dir()
    ], f"Unknown parameter space: {PARAMETER_SPACE}"
    data_folder = ROOT / "data" / PARAMETER_SPACE / "Snapshots"
    assert data_folder.exists(), f"Not found: {data_folder}"

    assert FIELD_NAME in ["Temperature", "Entropy"], f"Unknown field name: {FIELD_NAME}"
    match FIELD_NAME:
        case "Temperature":
            import_path = data_folder / "Training_Temperature.npy"
        case "Entropy":
            import_path = data_folder / "Training_entropy_gen_per_vol_thermal_log10.npy"

    logging.info(f"{import_path=}")
    export_folder = data_folder.parent / f"BasisFunctions{FIELD_NAME}"
    export_folder.mkdir(exist_ok=True)
    logging.info(f"{export_folder=}")

    data_set = np.load(import_path)[:, -1, :]

    logging.info(f"Shape of data set is {data_set.shape}")
    data_set_scaled = scaler.normalize(data_set)

    pod = POD(POD_snapshots=data_set_scaled, is_time_dependent=False)
    basis_fts_matrix, information_content = pod.perform_POD(accuracy=ACCURACY)
    logging.info(f"Cumulative information content = {np.cumsum(information_content)}")

    np.save(
        export_folder / (f"information_content_{ACCURACY:.1e}" + str(scaler) + ".npy"),
        information_content,
    )
    np.save(
        export_folder / (f"basis_fts_matrix_{ACCURACY:.1e}" + str(scaler) + ".npy"),
        basis_fts_matrix,
    )
    logging.info(f"Exported {len(basis_fts_matrix)} Basis Functions!")


if __name__ == "__main__":
    setup_logger(is_console=True)
    main()
