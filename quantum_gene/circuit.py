import numpy as np
import pandas as pd
import pennylane as qml
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pathlib import Path

#from preprocessing import edges_to_index

def edges_to_index(genes, edges):
    """
    Converts the edges dictionary (ie. edges_init) into a dictionary
    of indexes given a gene list.
    Parameters
    ----------
    genes : list
        The list of genes from the data set.
        [gene0, gene1, gene2, ...]
    edges : dict
        The list of edges with the gene name.
        [(gene0, gene1), (gene0, gene2), ...]
    Returns
    -------
    indexes = dict
        [[0, 1], [0, 2], ...]
    """
    indexes = []

    for edge in edges:
        control = genes.index(edge[0])
        target = genes.index(edge[1])
        indexes.append([control, target])

    return np.array(indexes)

class quantum_model(nn.Module):
    def __init__(
            self, genes, theta, edges, drop_zero = True, threshold = 0, 
            symmetry = True, backend = "default.qubit",
            ):
        #self.indexes = edges_to_index(genes, edges)
        super().__init__()
        self.ngenes = len(genes)
        self.genes = genes
        self.edges = edges
        self.symmetry = symmetry
       
        self.param_map, self.num_params = self.create_param_map()
        self.drop_zero = drop_zero
        self.threshold = threshold

        tensor_theta = torch.zeros(self.num_params, dtype = torch.float32)

        if isinstance(theta, (pd.Series, pd.DataFrame, dict)):

            for key, idx in self.param_map.items():
                if key in theta:
                    tensor_theta[idx] = float(theta[key])
                else:
                    pass
        elif isinstance(theta, (torch.Tensor, np.ndarray, list)):
            if not torch.is_tensor(theta):
                tensor_theta = torch.tensor(theta, dtype = torch.float32)
            else:
                tensor_theta = theta.float()

        self.theta = nn.Parameter(tensor_theta)

        if backend == "qiskit.remote":
            from qiskit_ibm_runtime import QiskitRuntimeService
            #self.service = QiskitRuntimeService()
            self.dev = qml.device("qiskit.remote", wires = self.genes, backend = "ibmq_qasm_simulator", shots = 8192)
            self.state_dev = qml.device("default.qubit", wires = self.genes)
            self.state_qnode = qml.QNode(lambda theta: qml.state(), self.state_dev, interface = "torch")
        elif backend == "qiskit.aer":
            from qiskit_aer import AerSimulator
            self.dev = qml.device("qiskit.aer", wires = self.genes, shots = 8192) #backend = AerSimulator()
            self.state_dev = qml.device("default.qubit", wires = self.genes)
            self.state_qnode = qml.QNode(lambda theta: qml.state(), self.dev, interface = "torch")
        else:
            self.dev = qml.device(backend, wires = self.genes)
            self.state_dev = qml.device(backend, wires = self.genes)
            self.state_qnode = qml.QNode(lambda theta: qml.state(), self.state_dev, interface = "torch")

        self.qnode = qml.QNode(self.circuit, self.dev, interface = "torch", diff_method = 'parameter-shift')
        
    
    def create_param_map(self):
        param_map = {}
        idx = 0

        for g in self.genes:
            param_map[(g,g)] = idx
            idx += 1

        for g1, g2 in self.edges:

            if self.symmetry:
                if (g1, g2) in param_map:
                    continue

                if (g2, g1) in param_map:
                    param_map[(g1, g2)] = param_map[(g2, g1)]
                else:
                    param_map[(g1, g2)] = idx
                    param_map[(g2, g1)] = idx
                    idx += 1
            else:
                param_map[(g1, g2)] = idx
                idx += 1
        return param_map, idx
    
    def get_theta(self, theta, control, target):
        if (control, target) in self.param_map:
            index = self.param_map[(control, target)]
            return theta[index]
        return None

    def count_controlled_rotation_gates(self):
        count = 0

        for edge in self.edges:
            control, target = edge
            control_idx = self.genes.index(control)
            target_idx = self.genes.index(target)

            if self.symmetry and control_idx > target_idx:
                continue

            if not self.symmetry and control_idx == target_idx:
                continue

            count += 1

        return count
    
    def enc_layer(self, theta):
        for gene in self.genes:
            val = self.get_theta(theta, gene, gene)
            qml.RY(val, wires = gene)
        qml.Barrier(wires = self.genes)
    
    def reg_layer(self, theta, threshold):

        threshold = threshold * np.pi/180
        
        for edge in self.edges:
            control, target = edge

            val = self.get_theta(theta, control, target)

            control_idx = self.genes.index(control)
            target_idx = self.genes.index(target)

            if self.symmetry:
                if control_idx > target_idx:
                    continue
            
            else:
                if control_idx == target_idx:
                    continue

            qml.CRY(val, wires = [control, target]) 
        qml.Barrier(wires = self.genes)

    def circuit(self, theta, threshold = 0):
        self.enc_layer(theta)
        self.reg_layer(theta, threshold)
        
        return qml.probs(wires = self.genes)
    
    def circuit_state(self, theta, threshold = 0):
        self.enc_layer(theta)
        self.reg_layer(theta, threshold)
        
        return qml.state()
    
    def evaluate(self, theta, filename = None, output_dir=None):
        if theta is None:
            theta = self.theta

        p_pred = self.qnode(theta, self.threshold)
        if filename is not None:
            fig, ax = qml.draw_mpl(self.qnode,
                         decimals=3, 
                         show_all_params=True,
                        )(theta, self.threshold)
            
            filename = f"circuit_{filename}_qubits_{self.ngenes}"

            if self.symmetry:
                filename = "symmetry_" + filename 

            output_dir = Path("." if output_dir is None else output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            plt.savefig(output_dir/f"{filename}.svg", format = 'svg')
            plt.savefig(output_dir/f"{filename}.pdf", format = 'pdf')
            plt.close(fig)

        if self.drop_zero:
            p_pred[0] = 0.0
            return p_pred / torch.sum(p_pred)

        return p_pred       

    def run_qiskit(self, theta, shots = 8192, backend = "aer_simulator"):
        qiskit_dev = qml.device('qiskit.aer', wires = self.genes, shots = shots)
        qiskit_qnode =  qml.QNode(self.circuit, qiskit_dev, interface = "numpy")
        probs = qiskit_qnode(theta.detach().cpu().numpy())

        if self.drop_zero:
            probs[0] = 0.0
            return probs/np.sum(probs)
        return probs

    def run_state(self, theta):
        return self.state_qnode(theta)
    
    def diff(self, theta):
        theta = theta.clone().detach().requires_grad_(True)
        theta.requires_grad_(True)
        dv = torch.autograd.functional.jacobian(self.qnode, theta)

        return dv.detach()
    
    def get_full_matrix(self):
        with torch.no_grad():
            matrix = np.zeros((self.ngenes, self.ngenes))
            for i, g_row in enumerate(self.genes):
                for j, g_col in enumerate(self.genes):
                    idx = self.param_map.get((g_row, g_col))
                    matrix[i,j] = self.theta[idx].item() if idx is not None else 0.0
            return pd.DataFrame(matrix, index = self.genes, columns = self.genes)
    
