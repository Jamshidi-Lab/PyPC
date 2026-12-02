#%% Libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

#%% Function

def plot_hist_dlc(
    data_list: list,
    label_list: list,
    color_list: list,
    plot_gaussian: bool = False,
    abs_values: bool = False,
    lower_bound: float = None,
    upper_bound: float = None,
    density: bool = False,
    log_scale: bool = False,
    fig_size: tuple = (8, 6),
    facecolour: str = 'white',
    alpha:float=1,
    bins: int = 30,
    grid: str = 'both',  # 'both', 'horizontal', 'vertical', or 'none'
    title: str = None,
    x_label: str = "Value",
    y_label: str = "Count",
    legends: bool = True,
    fontsize_title:int=20,
    fontsize_x_label:int=15,
    fontsize_y_label:int=15,
    fontsize_x_tick: int = 10,
    fontsize_y_tick: int = 10,
    fontsize_legends:int=15,
    out_file_name: str = None,
):
    fig, ax = plt.subplots(nrows=1,
                           ncols=1,
                           figsize=fig_size,
                           facecolor=facecolour)
    
    for i in range(len(data_list)):
        data = data_list[i]
        color = color_list[i]
        label = label_list[i]

        if lower_bound is not None:
            data = data[data > lower_bound]
        if upper_bound is not None:
            data = data[data < upper_bound]
        if abs_values:
            data = np.abs(data)

        ax.hist(data,
                density=density,
                alpha=alpha,
                color=color,
                bins=bins,
                label=f"{label}"
                )
        
        if plot_gaussian:
            mean = np.mean(data)
            std = np.std(data)
            x = np.linspace(min(data), max(data), 500)
            y = norm.pdf(x, mean, std) if density else norm.pdf(x, mean, std) * len(data) * (x[1] - x[0])
            ax.plot(x, y, color=color, linestyle='--', 
                    label=f"{label}: μ={mean:.6f}, σ={std:.6f}")

    if title:
        ax.set_title(title, fontsize=fontsize_title)
    ax.set_xlabel(x_label, fontsize=fontsize_x_label)
    ax.set_ylabel(y_label, fontsize=fontsize_y_label)
    
    if grid:
        if grid == 'both':
            ax.grid(True)
        elif grid == 'horizontal':
            ax.yaxis.grid(True)
        elif grid == 'vertical':
            ax.xaxis.grid(True)
        else:
            ax.grid(False)

    if fontsize_x_tick:
        ax.tick_params(axis='x', labelsize=fontsize_x_tick)
    if fontsize_y_tick:
        ax.tick_params(axis='y', labelsize=fontsize_y_tick)
    
    if legends:
        plt.legend(fontsize=fontsize_legends, loc="upper right")
    if log_scale:
        plt.yscale('log')
    if out_file_name:
        plt.savefig(out_file_name, dpi=300)
    plt.tight_layout()

    # Display inline in Jupyter, popup otherwise
    try:
        from IPython import get_ipython
        from IPython.display import display

        ip = get_ipython()
        if ip is not None and 'zmq' in str(type(ip)).lower():
            display(fig)
            plt.close(fig)
        else:
            plt.show()
    except Exception:
        plt.show()

def plot_hist_KDE(
    data_dict,
    fig_size=(8,6),
    facecolour='white',
    bins=30,
    x_label="Value",
    y_label="Density",
    title="Distribution Analysis",
    legends = True,
    out_file_name = "Dist_Plot.png" 
):
            
    fig, ax = plt.subplots(nrows=1,
                           ncols=1,
                           figsize=fig_size,
                           facecolor=facecolour)
            
    ax.plot(data_dict['x'],
            data_dict['y'],
            # label = f"{data_dict['tags'][n]} Fit",
            alpha=1,
            # color=c[n]
            )
    
    ax.hist(data_dict['values'],
            density=True,
            alpha=1,
            color='blue',
            bins=bins,
            # label=f"{data_dict['tags'][n]} Histogram"
            )
            
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_title(title, fontsize=15)
    ax.grid(True)
    
    # if legends:
        # plt.legend(fontsize=10, loc="upper right")
    # plt.yscale('log')
    # plt.ylim(5*1e-1)
    plt.tight_layout()
    # plt.savefig(out_file_name, dpi=300)

    # Display inline in Jupyter, popup otherwise
    try:
        from IPython import get_ipython
        from IPython.display import display

        ip = get_ipython()
        if ip is not None and 'zmq' in str(type(ip)).lower():
            display(fig)
            plt.close(fig)
        else:
            plt.show()
    except Exception:
        plt.show()

def plot_bar_xy(
    x,
    y,
    width=0.8,
    color='blue',
    fig_size=(8, 6),
    x_label="X-axis",
    y_label="Y-axis",
    title=None,
    grid=True,
    log_scale=False,
    fontsize_title: int = 20,
    fontsize_x_label: int = 15,
    fontsize_y_label: int = 15,
    fontsize_x_tick: int = 10,
    fontsize_y_tick: int = 10,
    out_file_name=None
):
    fig, ax = plt.subplots(figsize=fig_size)

    unique_x = sorted(list(set(x)))
    x_positions = np.arange(len(unique_x))

    # Create a mapping from original x values to their positions
    x_to_pos = {val: pos for pos, val in enumerate(unique_x)}
    bar_positions = [x_to_pos[val] for val in x]

    ax.bar(bar_positions, y, color=color, width=width)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(unique_x, rotation=45, ha='right')

    if title:
        ax.set_title(title, fontsize=fontsize_title)

    ax.set_xlabel(x_label, fontsize=fontsize_x_label)
    ax.set_ylabel(y_label, fontsize=fontsize_y_label)

    ax.grid(grid)

    if fontsize_x_tick:
        ax.tick_params(axis='x', labelsize=fontsize_x_tick)
    if fontsize_y_tick:
        ax.tick_params(axis='y', labelsize=fontsize_y_tick)

    if out_file_name:
        plt.savefig(out_file_name, dpi=300)

    plt.tight_layout()

    # Display inline in Jupyter, popup otherwise
    try:
        from IPython import get_ipython
        from IPython.display import display

        ip = get_ipython()
        if ip is not None and 'zmq' in str(type(ip)).lower():
            display(fig)
            plt.close(fig)
        else:
            plt.show()
    except Exception:
        plt.show()
