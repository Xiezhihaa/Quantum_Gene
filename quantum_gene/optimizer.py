import time
import numpy as np
import pandas as pd
import pennylane as qml
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.nn.parameter import Parameter
from torch.optim.lr_scheduler import StepLR

from quantum_gene.circuit import quantum_model

#from typing import List, Tuple, Dict
def loss_function(p_out, p_obs, method="kl-divergence"):
    if method == "kl-divergence":
        """
        L_{KL} = \sum p_out * log(p_out/p_obs) eq (5)
        """
        log = torch.log(p_out / p_obs)
        return torch.sum(p_out * log)

    elif method == "difference":
        err = torch.pow(p_out - p_obs, 2)
        return torch.sum(err)

    else:
        raise ValueError("No method to compute the loss function")
    
def loss_constraint(theta, ratio = 1.0):
    """
        L_cons = \sum \frac{1}{(theta^4 - (pi/2)^4)^2}}  eq (6)
    """
    func = torch.tensor(ratio, dtype = torch.float32, device = theta.device) / (torch.pow(theta**4 - (torch.tensor(np.pi, dtype = torch.float64, device = theta.device)/2)**4, 2))
    return torch.sum(func)

def loss_constraint_alt(theta, theta_init, ratio = 1.0):
    err = torch.pow(theta - theta_init.to(theta.device), 2)
    
    return ratio * torch.sum(err)


def compute_error(p_out, p_obs):
    err = torch.pow(p_out - p_obs, 2)
    return torch.sum(err).item()

def laplace_smooth(distribution, n_samples):
    """
    \hat{p}(x) = \frac{p(x) + alpha}{N + alpha * |X|} eq (12)
    alpha: smoothing parameter
    N: total number of occurrences in the distribution
    |X|: size of the distribution's support
    """
    alpha = 1.0
    dim = len(distribution) # |X|
    freq = torch.tensor(n_samples, dtype = torch.float64, device = distribution.device) * distribution #torch.tensor(distribution, dtype = torch.float64) # p
    N = torch.sum(freq) 

    freq = freq + alpha # p + alpha
    N = N + alpha * dim # N + alpha * |X|
    return freq / N, N


class model(nn.Module):
    def __init__(self, 
                 results, 
                 drop_zero = True,
                 epochs = 1000, 
                 learning_rate = 0.1, 
                 scheduler_step_size=50,
                 scheduler_gamma=0.5,
                 method = "kl-divergence", optimizer_type = "ADAM",
                 train_encoder = False, loss_threshold = 1e-6,
                 time_out = 3600, symmetry = True, device = "cpu", backend = "default.qubit",
                 output_dir="."):
        
        super().__init__()

        self.device = device
        self.backend = backend
        self.symmetry = symmetry

        self.results = results
        self.n_samples = results['n_samples'] # just like ncells in original paper
        self.ngenes = results['ngenes']
        self.genes = results['genes']

        p_obs = torch.tensor(results['p_obs'], dtype = torch.float32)
        self.p_obs = p_obs.reshape(2**self.ngenes).to(self.device)

        self.epochs = epochs
        self.lr = learning_rate
        self.scheduler_step_size = scheduler_step_size
        self.scheduler_gamma = scheduler_gamma
        self.method = method
        self.train_encoder = train_encoder
        self.drop_zero = drop_zero
        
        self.time_out = time_out
        #self.loss_threshold = (2 ** self.ngenes) * 1e-4
        self.loss_threshold = loss_threshold
        #self.threshold = threshold
        self.total_loss_history = []
        self.loss_history = []
        self.loss_ratio = 1

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        theta = results['theta_init'].copy()
        
        if self.symmetry:
            for edge in results['edges']:
                sym_edge = (edge[1], edge[0])

                if edge in theta and sym_edge in theta:
                    avg_val = (theta[edge] + theta[sym_edge])/2
                    theta[edge] = avg_val
                    theta[sym_edge] = avg_val
        
        self.qc_model = quantum_model(
            genes = self.genes,
            theta = theta,
            edges = results['edges'],
            drop_zero = self.drop_zero,
            #threshold = self.threshold,
            symmetry = self.symmetry,
            backend = self.backend
            ).to(self.device)

        self.theta_init = self.qc_model.theta.detach().clone().to(self.device)
        self.theta = self.qc_model.theta

        self.optim_type = optimizer_type
        if self.optim_type  == "Adam":
            self.optimizer = optim.Adam([self.theta], lr = self.lr)
        elif self.optim_type  == "SGD":
            self.optimizer = optim.SGD([self.theta], lr = self.lr)
        elif self.optim_type  == "RMSprop":
            self.optimizer = optim.RMSprop([self.theta], lr = self.lr)
        else:
            raise ValueError(f"Unsupported optimizer: {self.optim_type}")


    def compute_constraint(self):
            if not self.train_encoder:
                with torch.no_grad():
                    for gene in self.genes:
                        diag_idx = self.qc_model.param_map.get((gene, gene))
                        if diag_idx is not None:
                            self.theta.grad[diag_idx] = 0.0
    
    def get_theta(self):
        return self.theta.detach().cpu().numpy()
    """
    def total_loss_function(self, qc_model, theta, level, ratio):
        
        p_obs = torch.tensor(self.results[level]['p_obs'], dtype = torch.float64)
        p_out = qc_model.run(theta = theta)
        h_p_out, h_N_out = laplace_smooth(p_out, self.ncells)
        h_p_obs, h_N_obs = laplace_smooth(p_obs, self.ncells)
        loss = loss_function(h_p_out, h_p_obs, self.method) # L_{KL}
        cons = loss_constraint(theta, ratio) # L_cons
        error = compute_error(p_out, p_obs)
        #print(f"loss:{loss}")
        #print(f"cons: {cons}")
        #print(f"error:{error}")

        return loss + cons, loss, cons, error
    """
    
    def train(self):
        # show the initial quantum circuit
        print("\n--- Circuit Summary ---")
        print(f"Number of qubits: {self.ngenes}")
        print(f"Controlled rotation gates: {self.qc_model.count_controlled_rotation_gates()}")
        print(f"Symmetry: {self.symmetry}")

        print("\n--- Initial Circuit ---")
        _ = self.qc_model.evaluate(self.theta, 
                                   filename = "initial",
                                   output_dir=self.output_dir)

        window = 10
        step = 0
        per_epoch = 20
        result = {
            "genes": self.results["genes"],
            "p_obs": self.results["p_obs"],
            "edges": self.results["edges"],
            "theta": None,
            "train_loss": None,
            "full_matrix": [],
            "symmetry": self.symmetry,
        }

        scheduler = StepLR(self.optimizer, 
                           step_size = self.scheduler_step_size, 
                           gamma = self.scheduler_gamma,)

        start_time = time.time()
        print(f"\n---Starting Model Training---")
        for epoch in range(self.epochs):

            elapsed_time = time.time() - start_time
            if elapsed_time > self.time_out:
                print(f"Training stopped at {epoch + 1}/{self.epochs}")
                break

            self.optimizer.zero_grad()

            p_out = self.qc_model.evaluate(theta = self.theta)
            h_p_out, _ = laplace_smooth(p_out, self.n_samples)
            h_p_obs, _ = laplace_smooth(self.p_obs, self.n_samples)
            loss_val = loss_function(h_p_out, h_p_obs, self.method) # L_{KL}
            with torch.no_grad():
                cons_val = loss_constraint(self.theta, ratio = self.loss_ratio) # L_cons
                ratio = loss_val.item()/(cons_val.item() + 1e-12) # λ = L_KL / L_cons (eq 7)
            cons_val = loss_constraint(self.theta, ratio = ratio) 
            total_loss = loss_val + cons_val # L = L_{KL} + \lambda L_{cons} (eq 7)

            total_loss.backward()
            self.compute_constraint()
            self.optimizer.step()
            scheduler.step()

            self.total_loss_history.append(total_loss.item())
            self.loss_history.append(loss_val.item())

            if epoch%per_epoch == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"Epoch {epoch}/{self.epochs} Mean Total Loss: {total_loss.item():.6f}, Current LR: {current_lr:.10f}")

            if epoch >= window + 1:
                iloss = np.mean(self.loss_history[epoch - (window - 1): epoch + 1])
                floss = self.loss_history[epoch - window]
                delta = np.abs(floss - iloss)/iloss
            else:
                delta = self.loss_threshold

            result["full_matrix"].append(self.qc_model.get_full_matrix())

            if self.loss_threshold > delta:
                print(f"Training converged at epoch {epoch + 1}")

                break
        
        result['total_loss'] = self.total_loss_history
        result['train_loss'] = self.loss_history
        result['theta'] = self.theta
        
        # Draw train loss
        fig, axes = plt.subplots(1, 1, figsize=(8, 6))
        axes.set_title(f"Learning Curve (Loss)", fontsize=14, fontweight='bold')
        axes.set_xlabel("Epochs", fontsize=12)
        axes.set_ylabel("Loss", fontsize=12)
        axes.plot(range(len(self.loss_history)), self.loss_history, label=f"Train Loss", 
                color="tab:blue", linestyle="-", linewidth=2)
        axes.plot(range(len(self.total_loss_history)), self.total_loss_history, label=f"Train Total Loss", 
                color="tab:green", linestyle="-", linewidth=2)
        axes.legend(fontsize=10)
        axes.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()

        filename = f"train_loss_samples_{self.n_samples}_genes_{self.ngenes}_lr_{self.lr}_epoch_{self.epochs}"

        if self.symmetry:
            filename = "symmetry_" + filename

        plt.savefig(self.output_dir / f"{filename}.svg", format = 'svg', bbox_inches='tight')
        plt.savefig(self.output_dir / f"{filename}.pdf", format = 'pdf', bbox_inches='tight')
        plt.close(fig)

        filename = f"model_result_samples_{self.n_samples}_genes_{self.ngenes}_lr_{self.lr}_epoch_{self.epochs}"

        if self.symmetry:
            filename = "symmetry_" + filename

        torch.save(result, self.output_dir / f"{filename}.pt")
        print("Saving result successful")
        
        # return theta and matrix
        return self.theta, result["full_matrix"][-1]
