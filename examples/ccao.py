"""Thin adapter for a prepared CCAO residential training extract.

Use the filters and predictor list from the exact CCAO run being replicated.
This is not a replacement for the office's upstream preparation pipeline.
"""

def prepare_ccao(data):
    required = {"meta_sale_price", "meta_sale_date", "ind_pin_is_multicard", "sv_is_outlier"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing expected CCAO columns: {sorted(missing)}")
    # R filter(!flag) excludes missing flags. Preserve this policy for nullable booleans.
    eligible = data["ind_pin_is_multicard"].eq(False).fillna(False)
    eligible &= data["sv_is_outlier"].eq(False).fillna(False)
    return data.loc[eligible].copy()
