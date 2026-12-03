"""The paper's figure notebooks, in the order they must run, and the stats table each one writes."""
import re

NOTEBOOKS = ['00_data_build', 'figure_1', 'figure_2', 'figure_3', 'figure_4', 'figure_s4', 'figure_s5',
             'extra_cross_species_index', 'figure_5', 'figure_s1', 'figure_s2', 'figure_s3', 'figure_s6', 'figure_s7',
             'figure_s8', 'extra_noise_correlations', 'extra_analysis_windows', 'extra_pursuit_step']

def table_file(notebook):
    """paper_figures/tables/<file> written by the notebook, or None."""
    m = re.fullmatch(r'figure_(s?)(\d+)', notebook)
    if m:
        return f"{'ed_fig' if m.group(1) else 'fig'}{m.group(2)}.csv"
    return f'{notebook}.csv' if notebook.startswith('extra_') else None
