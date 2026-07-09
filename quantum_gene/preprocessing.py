import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm


# read csv
def process_raw_csv(fold_name, cell_genes, result_save_path = None):
    all_csv = glob.glob(os.path.join(fold_name, "*.csv"))
    print(f"Found {len(all_csv)} csv files.")

    extracted_data = []

    for file in tqdm(all_csv, desc = "Processing CSV files"):
        df_sample = pd.read_csv(file, index_col = 0)
        sample_id = os.path.basename(file).replace(".csv", "")
        sample_record = {"Sample_ID": sample_id}

        for cell_type, genes in cell_genes.items():
            if cell_type in df_sample.index:
                for gene in genes:
                    if gene in df_sample.columns:
                        value = df_sample.loc[cell_type, gene]
                    else:
                        value = 0.0
                    cell_name = cell_type.replace("means_per_cluster_mu_fg_", "")
                    col_name = f"{cell_name}_{gene}"
                    sample_record[col_name] = value

        extracted_data.append(sample_record)
    
    df = pd.DataFrame(extracted_data)
    df.set_index("Sample_ID", inplace=True)
    df = df.fillna(0.0)
    # Z-score
    df = (df - df.mean())/(df.std() + 1e-6)

    if result_save_path is not None:
        df.to_csv(result_save_path)
    return df

# order genes by how many True
def order_gene(dataframe, threshold = 0):
    mask = dataframe > threshold 
    counts = mask.sum(axis = 0).sort_values(ascending = False)
    ordered_genes = counts.index.tolist()
    return dataframe[ordered_genes]

# compute probabilities
def probabilities(ngenes, labels, counts, drop_zero = True):
    length = 2**ngenes
    prob = np.zeros(length)
    nlabels, _ = labels.shape
    idx = np.zeros(nlabels, dtype = int)
    for i in range(ngenes):
        idx = 2*idx + labels[:, i]
    prob[idx] = counts
    if drop_zero:
        prob[0] = 0.0
    return prob  / np.sum(prob)

def distribution(dataframe, threshold = 0, drop_zero = True):
    scdata = dataframe.to_numpy().T
    ngenes, _ = scdata.shape

    labels, counts = np.unique((scdata > threshold)+0, axis = 1, return_counts = True)
    labels = np.flip(labels, axis = 0).T
    probs = probabilities(ngenes, labels, counts, drop_zero)
    return probs

# compute activation ratios
def activation_ratios(dataframe, threshold = 0):
    scdata = dataframe.to_numpy().T
    _, ncells = scdata.shape
    return np.sum((scdata > threshold)+0, axis = 1) / ncells

# initialize theta for model
def theta_init(genes, method = "zeros", activation_ratios = None):
    ngenes = len(genes)
    index = pd.MultiIndex.from_product([genes, genes], names = ["control", "target"])

    if method == "zeros":
        theta = np.zeros(shape = (ngenes**2))
    elif method == "normal":
        theta = np.random.normal(0, 1, size = (ngenes**2))
    elif method == "uniform":
        theta = np.random.uniform(-1, 1, size = (ngenes**2))
    
    sr = pd.Series(np.pi*theta, index = index)
    flag_act = "" if activation_ratios is not None else "out"

    if activation_ratios is not None:
        sqrt_activation = np.sqrt(activation_ratios)
        theta_encoder = 2*np.arcsin(sqrt_activation)
        for i, gene in enumerate(genes):
            sr[gene, gene] = theta_encoder[i]
    else:
        for gene in genes:
            sr[gene, gene] = np.pi/2

    return sr

def edges_init(genes):
    combinations = []
    for g1 in genes:
        for g2 in genes:
            if g1 != g2:
                combinations.append((g1, g2))
    return combinations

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