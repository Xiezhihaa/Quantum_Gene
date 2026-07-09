# A PennyLane-based QuantumGRN
## Overview
A PennyLane-based quantum circuit model for inferring gene regulatory networks for single-cell transcriptomic data from [QuantumGRN](https://www.nature.com/articles/s41534-023-00740-6) and [Alz-QNet](https://www.sciencedirect.com/science/article/abs/pii/S0010482525011886). 


The original [QuantumGRN](https://github.com/cailab-tamu/QuantumGRN/tree/main) and [Alz-QNet](https://github.com/NeeravSreekumar/AD_Quantum/tree/main) implementations are based on Qiskit and manually derived gradients. This repository rewrites the workflow with PennyLane and PyTorch autograd, while keeping the data preprocessing and circuit design close to the original methods.

## Relation to QuantumGRN and Alz-QNet

This repository is a PennyLane/PyTorch reimplementation inspired by QuantumGRN and Alz-QNet. It is not an official reproduction of either repository. The main differences are:

- Qiskit circuits are rewritten with PennyLane.
- Manually derived gradients are replaced with PyTorch autograd through PennyLane.
- Optimizers are configurable through Hydra.
- `model.symmetry=false` uses the full directed QGRN-style circuit.
- `model.symmetry=true` uses the reduced Alz-QNet-style circuit with upper-triangular controlled-rotation gates.

## Installation
Create a Python environment with conda. Python `3.10` is required to use my package.

```bash
conda create -n q-gene python=3.10
conda activate q-gene
pip install -e .
```

## Run Example

Run training with the default configuration

```bash
python train.py
```

The data pipeline supports CSV or TXT files that can be read by `pandas.read_csv` , just put your data in file `Data/your_file_name`, and create new `you_data_name.yaml` and change the `cached_csv_path`, `raw_folder` and `cell_genes` based on your needs, if your file format is CSV, replace the `sep: "\t"` to `sep: ","` and turn `transpose` to `false`. In the following example, we use the data from [QuantumGRN](https://github.com/cailab-tamu/QuantumGRN/tree/main). 

If you want to adjust the hyperparameter:

```bash
python train.py \
    data=your_data_name \
    exp_tag=your_tag_name \
    model.symmetry=False \
    model.backend="lightning.cuda" \
    trainer.epochs=your_epochs \
    trainer.optimizer.cls="optimizer_types" \
    trainer.optimizer.lr=learning_rate \
    trainer.scheduler.step_size=step_size \
    trainer.scheduler.gamma=gamma \
    trainer.loss_threshold=loss_threshold \
    trainer.time_out=time_out \
    trainer.seed=your_seed \
    device="cuda" 
```
Note that gradient calculation and optimization are slightly different from the original implementations. To use the  Alz-QNet-style reduced circuit, set `model.symmetry` to `True`. This mode assumes symmetric gene-pair interactions and keeps only the upper-triangular controlled-rotation gates, reducing the gate count from `n(n-1)` to `n(n-1)/2`. Note that the two modes can produce very different results under same optimization hyperparameter.

The following two pictures are example of the circuit by using QuantumGRN and Alz-QNet respectively.

<br>
<p align="center">
  <img src="picture/circuit_pred_circ_model_result_samples_28208_genes_6_lr_0.05_epoch_1087_qubits_6.svg" alt="Overview" width="100%" height="auto">
</p>

<br>
<p align="center">
  <img src="picture/symmetry_circuit_initial_qubits_6.svg" alt="Overview" width="100%" height="auto">
</p>


After training, the result include training trajectory and parameters of the model are stored in the `outputs/${project.name}/${exp_tag}`, and you can plot gene regulatory network via `plot.py`. The detailed instruction are listed in `tutorial.ipynb`

<h2 id="authors">🖌️ Authors</h2>
# A PennyLane-based QuantumGRN
## Overview
A PennyLane-based quantum circuit model for inferring gene regulatory networks for single-cell transcriptomic data from [QuantumGRN](https://www.nature.com/articles/s41534-023-00740-6) and [Alz-QNet](https://www.sciencedirect.com/science/article/abs/pii/S0010482525011886). 


The original [QuantumGRN](https://github.com/cailab-tamu/QuantumGRN/tree/main) and [Alz-QNet](https://github.com/NeeravSreekumar/AD_Quantum/tree/main) implementations are based on Qiskit and manually derived gradients. This repository rewrites the workflow with PennyLane and PyTorch autograd, while keeping the data preprocessing and circuit design close to the original methods.

## Relation to QuantumGRN and Alz-QNet

This repository is a PennyLane/PyTorch reimplementation inspired by QuantumGRN and Alz-QNet. It is not an official reproduction of either repository. The main differences are:

- Qiskit circuits are rewritten with PennyLane.
- Manually derived gradients are replaced with PyTorch autograd through PennyLane.
- Optimizers are configurable through Hydra.
- `model.symmetry=false` uses the full directed QGRN-style circuit.
- `model.symmetry=true` uses the reduced Alz-QNet-style circuit with upper-triangular controlled-rotation gates.

## Installation
Create a Python environment with conda. Python `3.10` is required to use my package.

```bash
conda create -n q-gene python=3.10
conda activate q-gene
pip install -e .
```

## Run Example

Run training with the default configuration

```bash
python train.py
```

The data pipeline supports CSV or TXT files that can be read by `pandas.read_csv` , just put your data in file `Data/your_file_name`, and create new `you_data_name.yaml` and change the `cached_csv_path`, `raw_folder` and `cell_genes` based on your needs, if your file format is CSV, replace the `sep: "\t"` to `sep: ","` and turn `transpose` to `false`. In the following example, we use the data from [QuantumGRN](https://github.com/cailab-tamu/QuantumGRN/tree/main). 

If you want to adjust the hyperparameter:

```bash
python train.py \
    data=your_data_name \
    exp_tag=your_tag_name \
    model.symmetry=False \
    model.backend="lightning.cuda" \
    trainer.epochs=your_epochs \
    trainer.optimizer.cls="optimizer_types" \
    trainer.optimizer.lr=learning_rate \
    trainer.scheduler.step_size=step_size \
    trainer.scheduler.gamma=gamma \
    trainer.loss_threshold=loss_threshold \
    trainer.time_out=time_out \
    trainer.seed=your_seed \
    device="cuda" 
```
Note that gradient calculation and optimization are slightly different from the original implementations. To use the  Alz-QNet-style reduced circuit, set `model.symmetry` to `True`. This mode assumes symmetric gene-pair interactions and keeps only the upper-triangular controlled-rotation gates, reducing the gate count from `n(n-1)` to `n(n-1)/2`. Note that the two modes can produce very different results under same optimization hyperparameter.

The following two pictures are example of the circuit by using QuantumGRN and Alz-QNet respectively.

<br>
<p align="center">
  <img src="picture/circuit_pred_circ_model_result_samples_28208_genes_6_lr_0.05_epoch_1087_qubits_6.svg" alt="Overview" width="100%" height="auto">
</p>

<br>
<p align="center">
  <img src="picture/symmetry_circuit_initial_qubits_6.svg" alt="Overview" width="100%" height="auto">
</p>


After training, the result include training trajectory and parameters of the model are stored in the `outputs/${project.name}/${exp_tag}`, and you can plot gene regulatory network via `plot.py`. The detailed instruction are listed in `tutorial.ipynb`

<h2 id="authors">🖌️ Authors</h2>
[Yu-Cheng Lin](https://github.com/Xiezhihaa)