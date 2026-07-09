import pandas as pd
from pathlib import Path
from quantum_gene.preprocessing import (
    activation_ratios,
    distribution,
    edges_init,
    order_gene,
    process_raw_csv,
    theta_init,
)

def load_expression_dataframe(cfg):
    if cfg.data.mode == "cached_csv":
        sep = cfg.data.get("sep", ",")
        dataframe = pd.read_csv(cfg.data.cached_csv_path, 
                                sep=sep,
                                index_col=cfg.data.index_column)
        if cfg.data.get("transpose", False):
            dataframe = dataframe.T

        return dataframe

    if cfg.data.mode == "raw_csv":
        return process_raw_csv(
            fold_name=cfg.data.raw_folder,
            cell_genes=dict(cfg.data.cell_genes),
            result_save_path=None,
        )

    raise ValueError(f"Unsupported data mode: {cfg.data.mode}")

def create_training_results(cfg):
    dataframe = load_expression_dataframe(cfg)
    n_samples, n_cell_genes = dataframe.shape

    dataframe = order_gene(dataframe, threshold=cfg.data.threshold)
    genes = dataframe.columns.tolist()

    p_obs = distribution(
        dataframe,
        threshold=cfg.data.threshold,
        drop_zero=cfg.data.drop_zero,
    )
    activation = activation_ratios(dataframe, threshold=cfg.data.threshold)
    theta = theta_init(genes=genes, activation_ratios=activation)
    edges = edges_init(genes)

    return {
        "genes": genes,
        "n_samples": n_samples,
        "ngenes": n_cell_genes,
        "p_obs": p_obs,
        "theta_init": theta,
        "edges": edges,
    }