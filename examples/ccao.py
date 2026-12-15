"""Thin adapter for a prepared CCAO residential training extract.

Use the filters and predictor list from the exact CCAO run being replicated.
This is not a replacement for the office's upstream preparation pipeline.
"""

def prepare_ccao(data):
    cols=['meta_sale_price','meta_sale_date','ind_pin_is_multicard','sv_is_outlier']
    missing=set(cols)-set(data.columns)
    if missing: raise ValueError(f'Missing expected CCAO columns: {sorted(missing)}')
    return data.loc[(data.ind_pin_is_multicard==False)&(data.sv_is_outlier==False)].copy()
