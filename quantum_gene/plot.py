import torch
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path
from quantum_gene.circuit import quantum_model
from matplotlib.pyplot import figure


__all__ = ["mini_hist", "comparison_hist"]

def _qsc_labels(ngenes):
    """
    Retrieves a complete set of basis state in the QuantumGRN given the number
    of genes. It is used in histogram visualization.
    Parameters
    ----------
    ngenes : int
        The number of genes for GRN modelling.
    Returns
    -------
    labels : list
        The complete set of basis state in the GRN modelling.
    Raises
    ------
    TypeError
        If the ngene parameters is not an integer.
    """
    if not isinstance(ngenes, int):
        raise TypeError("The number of genes must be an integer value")
    labels = []

    for i in range(2**ngenes):
        label = np.binary_repr(i, width=ngenes)
        labels.append(label)

    return labels

def mini_hist(ngenes, distribution, limit=0.02,
              ymax=1.0, mask=None, filename=None,
              x_label="Cell activation state",
              y_label="Count(%)",
              title="Distribution",
              output_dir=None):
    """
    Generates a barplot of the states with higher probabilty than the limit
    or same as the mask.
    Parameters
    ----------
    ngenes : int
        The number of genes
    distribution : np.array
        The probability distribution. Either `p_obs` or `p_out`.
    limit : float
        The threshold value to show an state.
    ymax :float
        The vertical top limit.
    mask : np.array
        An array of booleans that select which states to plot. If not provided,
        the limit would set the mask.
    filename : str
        The file name to export the image. It should have the file extension.
    x_label : str
        The label for the horizontal axis.
    y_label : str
        The label for the vertical axis.
    title : str
        The title for the barplot.
    Returns
    -------
    mask : np.array
        The selected state for a given limit. If it is already defined, the
        same array is returned
    """

    if torch.is_tensor(distribution):
        distribution = distribution.detach().cpu().numpy().flatten()


    mask = distribution > limit if mask is None else mask
    length = np.sum(mask)
    labels = np.array(_qsc_labels(ngenes))
    labels = labels[mask]

    x = np.arange(length)
    y = distribution
    y = np.round(y[mask],3)

    plt.figure(figsize=(length / 4, 4))
    plt.bar(x, y)
    plt.xlim([-1, length])
    plt.ylim([0, ymax])
    plt.xticks(x, labels, rotation=90)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)

    for i, value, in enumerate(y):
        plt.text(x[i], value + 0.04 * ymax, value,
                 horizontalalignment="center",
                 verticalalignment="bottom",
                 rotation=90)


   
    output_dir = Path("." if output_dir is None else output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"{filename}.svg", format='svg', transparent=False, bbox_inches='tight')
    plt.savefig(output_dir / f"{filename}.pdf", format='pdf', transparent=False, bbox_inches='tight')
    
    plt.close()

    return mask


def comparison_hist(ngenes, p_obs, p_out, limit=0.02,
                    ymax=1.0, mask=None, filename=None,
                    x_label="Cell activation state",
                    y_label="Count(%)",
                    title="Comparison of distributions",
                    tags=["p^{obs}", "p^{out}"],
                    output_dir=None):
    """
    Generates a comparison barplot between the `p_obs` and `p_out` that shows
    the states with higher probabilty than the limit or same as the mask.
    Parameters
    ----------
    ngenes : int
        The number of genes
    p_obs : np.array
        The observed probability distribution `p_obs`
    p_out : np.array
        The output probability distribution `p_out`
    limit : float
        The threshold value to show an state.
    ymax : float
        The vertical top limit.
    mask : np.array
        An array of booleans that select which states to plot. If not provided,
        the limit would set the mask.
    filenames : str
        The file name to export the image. It should have the file extension.
    x_label : str
        The label for the horizontal axis.
    y_label : str
        The label for the vertical axis.
    title : str
        The title for the barplot.
    tags : list
        Labels of each distribution in the comparison (legend).
    """

    if torch.is_tensor(p_obs):
        p_obs = p_obs.detach().cpu().numpy().flatten()
    else:
        p_obs = np.array(p_obs).flatten()

    if not isinstance(p_out, np.ndarray):
        if hasattr(p_out, 'detach'):
            p_out = p_out.detach().cpu().numpy()
        else:
            p_out = np.array(p_out)

    length = np.sum(mask)
    labels = np.array(_qsc_labels(ngenes))
    labels = labels[mask]

    x = 2 * np.arange(length)
    X = np.round(p_obs[mask],4)
    Y = np.round(p_out[mask],4)

    plt.figure(figsize=(length * 0.5, 4))
    plt.bar(x-0.3, X, width=0.5, label="${}$".format(tags[0]))
    plt.bar(x+0.3, Y, width=0.5, label="${}$".format(tags[1]))
    plt.xlim([-1, 2 * length])
    plt.ylim([0, ymax])
    plt.xticks(x, labels, rotation=90, fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend()

    for i, (value_x, value_y) in enumerate(zip(X, Y)):
        plt.text(x[i]-0.3, value_x + 0.04*ymax, value_x,
                 horizontalalignment="center",
                 verticalalignment="bottom",
                 rotation=90, fontsize=9)

        plt.text(x[i]+0.3, value_y + 0.04*ymax, value_y,
                 horizontalalignment="center",
                 verticalalignment="bottom",
                 rotation=90, fontsize=9)

    output_dir = Path("." if output_dir is None else output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_dir/f"{filename}.svg", format = 'svg', transparent=False,bbox_inches='tight')
    plt.savefig(output_dir/f"{filename}.pdf", format = 'pdf', transparent=False,bbox_inches='tight')
    plt.close()

def plot_comparison_hist(file_path, output_dir=None):
    
    result = torch.load(file_path, weights_only=False)

    ngenes = len(result['genes'])

    pred_model = quantum_model(
        genes = result['genes'], 
        theta = result['theta'], 
        edges = result['edges'],
        symmetry=result.get("symmetry", True),
        )
    
    filename = Path(file_path).stem
    circ_filename = f"pred_circ_{filename}"

    p_pred = pred_model.evaluate(theta = result['theta'],
                                 filename = circ_filename,
                                 output_dir=output_dir,).reshape(2**ngenes)
    print(p_pred)

    mask = mini_hist(ngenes, result['p_obs'], limit=0.01, ymax=0.10,
                     title="Observed distribution",
                     filename= f"p_obs_{filename}",
                     output_dir=output_dir,)

    comparison_hist(ngenes, 
                    result['p_obs'], 
                    p_pred, 
                    limit=0.01, 
                    ymax=0.10, 
                    mask=mask,
                    filename= f"comparison_obs_out_{filename}", 
                    tags=["p^{obs}", "p^{out}"], 
                    output_dir=output_dir)
