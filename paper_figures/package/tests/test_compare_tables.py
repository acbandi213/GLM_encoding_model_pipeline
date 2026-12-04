import numpy as np, pandas as pd
from paper_figures.package.compare_tables import compare

COLS = ['Panel', 'Dataset', 'Measure', 'Group / comparison', 'n', 'Unit of n', 'Mean', 's.e.m.', 'Test', 'Statistic', 'P', 'Notebook location']
def _w(tmp, name, rows):
    p = tmp / name; pd.DataFrame(rows, columns=COLS).to_csv(p, index=False); return str(p)
A = [['c', 'mouse', 'acc', 'TI', 39, 'sessions', 0.9012345678, 0.01, 'wilcoxon', 'W = 12.5', 1e-9, 'figure_4.ipynb, cell 3'],
     ['c', 'mouse', 'acc', 'TD', 39, 'sessions', np.nan, np.nan, 'wilcoxon', np.nan, np.nan, 'figure_4.ipynb, cell 3']]
def _mod(i, col, val):
    B = [list(A[0]), list(A[1])]; B[i][COLS.index(col)] = val; return B

def test_identical_and_reordered_match(tmp_path):
    r = compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', A[::-1]))
    assert r['match'] and r['max_rel'] == 0 and not r['missing'] and not r['extra'] and r['rows'] == 2

def test_value_beyond_tolerance_is_reported(tmp_path):
    r = compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', _mod(0, 'Mean', 0.9013)))
    assert not r['match'] and r['diffs'][0]['column'] == 'Mean' and r['diffs'][0]['key'] == ('c', 'mouse', 'acc', 'TI')

def test_within_tolerance_matches(tmp_path):
    assert compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', _mod(0, 'Mean', A[0][6] * (1 + 1e-8))))['match']

def test_count_change_and_string_change_fail(tmp_path):
    assert not compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', _mod(0, 'n', 38)))['match']
    assert not compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'c.csv', _mod(0, 'Test', 'ttest')))['match']

def test_number_inside_text_is_compared_as_a_number(tmp_path):
    assert compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', _mod(0, 'Statistic', 'W = 12.50000001')))['match']
    assert not compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'c.csv', _mod(0, 'Statistic', 'W = 13.5')))['match']
    assert not compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'd.csv', _mod(0, 'Statistic', 'U = 12.5')))['match']

def test_nan_against_a_value_fails(tmp_path):
    assert not compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', _mod(1, 'Mean', 0.5)))['match']

def test_tiny_p_values_are_compared_relatively(tmp_path):
    assert not compare(_w(tmp_path, 'a.csv', _mod(0, 'P', 1e-20)), _w(tmp_path, 'b.csv', _mod(0, 'P', 1e-12)))['match']

def test_notebook_location_is_not_compared(tmp_path):
    assert compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', _mod(0, 'Notebook location', 'figure_4.ipynb, cell 9')))['match']

def test_missing_and_extra_rows(tmp_path):
    new = A[:1] + [['d', 'monkey', 'acc', 'TI', 18, 'sessions', 0.5, 0.1, 'wilcoxon', 'W = 1', 0.5, 'x']]
    r = compare(_w(tmp_path, 'a.csv', A), _w(tmp_path, 'b.csv', new))
    assert not r['match'] and r['missing'] == [('c', 'mouse', 'acc', 'TD')] and r['extra'] == [('d', 'monkey', 'acc', 'TI')]

def test_rounded_text_allows_one_unit_in_the_last_printed_digit(tmp_path):
    a = _w(tmp_path, 'a.csv', _mod(0, 'Statistic', 'slope = -0.100 per 10%, r = -0.570'))
    assert compare(a, _w(tmp_path, 'b.csv', _mod(0, 'Statistic', 'slope = -0.100 per 10%, r = -0.571')))['match']
    assert not compare(a, _w(tmp_path, 'c.csv', _mod(0, 'Statistic', 'slope = -0.100 per 10%, r = -0.575')))['match']

def test_whole_number_inside_text_must_be_identical(tmp_path):
    a = _mod(0, 'Statistic', '-9.5 [-18.8, -0.2] % (9 animals)')
    assert compare(_w(tmp_path, 'a.csv', a), _w(tmp_path, 'b.csv', _mod(0, 'Statistic', '-9.4 [-18.9, -0.1] % (9 animals)')))['match']
    assert not compare(_w(tmp_path, 'a.csv', a), _w(tmp_path, 'c.csv', _mod(0, 'Statistic', '-9.5 [-18.8, -0.2] % (8 animals)')))['match']
