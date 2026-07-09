import os
import sys
import torch
import textwrap
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path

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

def _coordinates_graph(ngenes):
    angle = 2 * np.pi / ngenes
    angles = np.arange(ngenes) * angle
    x = np.cos(angles) + 1
    y = np.sin(angles) + 1
    return x, y


def draw_network(file_path, threshold=1, output_dir=None):
    """
    Draw the network representation of the QuantumGRN model.
    Parameters
    ----------
    genes : list
        The gene list from the dataset.
    edges : list
        The edges for the QuantumGRN model.
    theta : pd.Series
        The theta values in the QuantumGRN model.
    threshold : float
        The threshold for dropping edges from the network. Details in the
        manuscript
    filaname : str
        The file name to export th eimage. It should have te file extension.
    """
    result = torch.load(file_path, weights_only=False)
    genes = result["genes"]
    edges = result["edges"]
    matrix = result["full_matrix"][-1]
    threshold = threshold* np.pi / 180

    is_symmetric = np.allclose(matrix.values, matrix.T.values, atol = 1e-5)
    
    active_edges = []
    active_weights = []
    active_colors = []

    for edge in edges:
        control, target = edge

        if control == target:
            continue
        
        weight = matrix.loc[control, target]

        if np.abs(weight) > threshold:
            active_edges.append((control, target))
            active_weights.append(weight)
            active_colors.append("#70AD47" if weight >= 0 else "#FF0000")

    if is_symmetric:
        net = nx.Graph()
        
    else:
        net = nx.DiGraph()

    net.add_nodes_from(genes)
    weigths = [30 * np.abs(w) / np.pi for w in active_weights]

    for i, edge in enumerate(active_edges):
        net.add_edge(edge[0], edge[1], weight = weigths[i], color = active_colors[i])

    x, y = _coordinates_graph(len(genes))
    pos = {gene: (x[i], y[i]) for i, gene in enumerate(genes)}
    
    plt.figure(figsize = (8,8))

    nx.draw_networkx_nodes(
        net, pos,
        node_color = "#DAE3F3",
        node_size = 500,
        edgecolors = "#2F528F",
        linewidths = 1.5
    )

    if len(active_edges) > 0:
        edges_drawn = list(net.edges())
        edge_weights = [net[u][v]['weight'] for u, v in edges_drawn]
        edge_colors = [net[u][v]['color'] for u, v in edges_drawn]
        
        if is_symmetric:
            nx.draw_networkx_edges(
                net, pos,
                edgelist = edges_drawn,
                width = edge_weights,
                edge_color = edge_colors,
                alpha = 0.8,
                arrows = False,
                )

        else:
            
            nx.draw_networkx_edges(
                net, pos,
                edgelist = edges_drawn,
                width = edge_weights,
                edge_color = edge_colors,
                alpha = 0.8,
                arrows = True,
                arrowsize = 15,
                connectionstyle= 'arc3,rad=0.1'
                )
            
    wrapped_labels = {gene: textwrap.fill(gene, width = 15)
                      for gene in genes}

    nx.draw_networkx_labels(
        net, pos,
        labels = wrapped_labels,
        font_size = 9,
        font_weight = "bold",
        font_color= 'black'
    )

    plt.axis('off')
    
    output_dir = Path("." if output_dir is None else output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(file_path).stem
    plt.savefig(output_dir/f"GRN_{filename}.svg", format = 'svg', bbox_inches='tight')
    plt.savefig(output_dir/f"GRN_{filename}.pdf", format = 'pdf', bbox_inches='tight')

    plt.close()