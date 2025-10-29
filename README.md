# Non-Intrusive Reduced Basis Code for convection-dominated fault systems.

his code demonstrate the construction of surrogate models for hydrothermal models consisting of a host rock and fault zone in the paper "Surrogate models in convection-dominated fault systems:
Considerations for efficient and reliable realizations" by Thomas Simader, Denise Degen, Tobias Meier, Horst Rueter, and Florian Wellmann. The non-intrusive reduced basis method is a physics-based machine learning technique originating from the field of projection based model order reduction methods. In addition, it demonstrates the calculation of the entropy generation number $N_s$. 
The code has been adapted after the following references:
- Denise Degen., Mauro Cacace, & Florian Wellmann. (2022). Non-Intrusive Reduced Basis Method for the Case Study of Groß Schönebeck. Corresponding Data Repository: Zenodo - https://doi.org/10.5281/zenodo.7016427
- Denise Degen, Daniel Caviedes Voullième, Susanne Buiter, Harrie-Jan Hendriks Franssen, Harry Vereecken, Ana González-Nicolás, & Florian Wellmann. (2023). Non-Intrusive Reduced Basis Code for Geothermal, Geodynamic, and Hydrology Benchmarks. Coressponding Data Repository: Zenodo - https://doi.org/10.5281/zenodo.8369108
- Degen, D., Ziegler, M., Heidbach, O., Henk, A., Reiter, K., & Wellmann, F. (2024). Non-Intrusive Reduced Basis Code for Elastic Geomechanical Models. Zenodo. https://doi.org/10.5281/zenodo.13767010

## Getting Started
The Python package and project manager `uv` (https://docs.astral.sh/uv/) can be used to initilise the virtual environment. Inside the project folder run (uv version >= 0.8.3):
```
uv sync
```

This commnand will set up the virtual environment and resolve all dependencies.

### Datasets
According to the chapters, the `data` folder contains the following subfolders. To run the scripts for the respective data sets, name the variable `PARAMETER_SPACE` according to the subfolder names.

```shell
├── VaryingDelta # Chapter 3.2
├── VaryingDelta_physicalprecon # Chapter 3.3
├── VaryingMultiple # Chapter 3.5
├── VaryingTh # Chapter 3.1
├── VaryingTh_phyiscalprecon # Chapter 3.3
└── Varyingkf # Chapter 3.4
```

### Code

#### scripts/A_sampling.py
Demonstrates parameter sampling for training and test data.
#### scripts/B_POD.py
Demonstrates the determination of the basis functions via Proper Orthogonal Decomposition (POD).
#### scripts/C_coefficients_model.py
Demonstrates the projection step to map the parameters onto the reduced coefficients via feed forward neural networks. It also contains a purely data-driven apporach by setting `IS_DATA_DRIVEN = True`. 
#### scripts/D_online_stage.ipynb
Demonstrates the online stage of the surrogate. Before running the notebook, it is necessary to extract the basis functions in `B_POD.py` and run the projection step in `C_coefficients_model.py`. The respective checkpoint path of the NN has to be inserted in the variable `chk_pt_path`.

