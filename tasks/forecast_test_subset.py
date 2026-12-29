import os
import numpy as np
import pandas as pd
from src.fc_prophet import (compute_covariance_matrices, summing_matrix, 
                            mint_reconcile, fc_bottom_up_test)
#from src.fc_prophet import tune_total, bottom_up_models, top_down_total, fc_bottom_up_test, cal_residual_matrix, compute_covariance_matrices, summing_matrix, mint_reconcile
import sys
import ast
from config.settings import OUTPUT_PATH

# names of the three forecast variants -> column sufix used in long/wide tables
VARIANTS = {"base": "yhat", "mint": "yhat_mint", "mint_shrink": "yhat_mint_shrink"}

#-----------------------------------------------------------------
# helpers
#-----------------------------------------------------------------

def _matrix_to_long(mat, labels, dates, name):
    """(n_series x n_dates) matrix -> long df: ds, serie, <name>"""
    df = pd.DataFrame(mat, index = labels, columns = dates)
    df = df.rename_axis("serie").reset_index().melt(id_vars = "serie", var_name = "ds", value_name=name)
    df["ds"] = pd.to_datetime(df["ds"])
    return df


CAPACITY_COL = "capacidad"              # daily capacity, same units a y (patients/day)
CAPACITY_MAX_COL = "capacidad_max"      # capacidad ceilling to plot against the forecast

def _actuals_long(df, equipos, regressors=None, capacity_col = CAPACITY_COL):
    """Actual y per equipment + total (= sum of equipment) in long format: ds, serie, y [, regressors].
    Regressors: equipment rows carry the equiment's own values; the 'total' row carries the regressors
    averaged across equipments -- exactly what the total model sees
    (groupby("ds")[regressors].mean() in top_down_total/ fc_bottom_up_test)."""
    d = df.copy()
    d["ds"] = pd.to_datetime(d["ds"])
    piv = d.pivot_table(index = "ds", columns = "equipo", values = "y", aggfunc="sum").reindex(columns=list(equipos))
    piv.insert(0, "total", piv.sum(axis=1))
    out = piv.rename_axis("serie", axis=1).reset_index().melt(id_vars="ds", value_name="y")
    if regressors:
        reg_team = (d[d["equipo"].isin(list(equipos))].drop_duplicates(["ds", "equipo"]).rename(columns={"equipo": "serie"})[["ds", "serie"] + list(regressors)])
        reg_total = d.groupby("ds")[list(regressors)].mean().reset_index()
        reg_total.insert(1, "serie", "total")
        out = out.merge(pd.concat([reg_total, reg_team], ignore_index=True), on=["ds", "serie"], how="left")

        if capacity_col in regressors:
            cap_total = d[d["equipo"].isin(list(equipos))].drop_duplicates(["ds","equipo"]).groupby("ds")[capacity_col].sum()
            out[CAPACITY_MAX_COL] = out[capacity_col]
            is_tot = out["serie"] == "total"
            out.loc[is_tot, CAPACITY_MAX_COL] = out.loc[is_tot, "ds"].map(cap_total).values
    return out

def _build_tables(dates, labels, y_long, mats):
    """y_long: ds, serie, y [,regressors]. mats: dict {column_name: matrix}. Returns long and wide tables.
    Column order: y, forecast, regressors."""
    reg_cols = [c for c in y_long.columns if c not in ("ds", "serie", "y")]
    long_df = y_long.copy()
    for name, mat in mats.items():
        long_df = long_df.merge(_matrix_to_long(mat, labels, dates, name), on =["ds","serie"], how ="outer")
    measures = ["y"] + list(mats) + reg_cols    
    order = {s: i for i, s in enumerate(labels)}
    long_df = (long_df.assign(_o=long_df["serie"].map(order))
               .sort_values(["_o","ds"]).drop(columns="_o").reset_index(drop=True))
    long_df = long_df[["ds", "serie"] + measures ]
    # wide: one row per date, one column per <measure>_<serie> (e.g. capacidad_HALCYON, festivo_total)
    wide = long_df.pivot(index = "ds", columns = "serie", values=measures)
    wide = wide.reindex(columns=pd.MultiIndex.from_product([measures, labels]))
    wide.columns = [f"{m}_{s}" for m,s in wide.columns]
    return long_df, wide.reset_index()

TABLEAU_MEASURES = ["y","yhat", "yhat_mint", "yhat_mint_shrink", "capacidad", "festivo", "fin_de_semana",
                    "control_de_calidad", "falla","mantenimiento"]

def _tableau_long(fc_long, split=None, measures=TABLEAU_MEASURES):
    """
    Fully long table for Tableau: ds, split, Equipo, serie, values 
    Equipo = team (or 'total'): serie = measure name(y, yhat,...,capacidad, festivo, ...).
    Measures missing from fc_long are skipped."""
    d = fc_long.copy()
    if "split" not in d.columns:
        d["split"] = split

    cols = [m for m in measures if m in d.columns]
    out = (d.melt(id_vars = ["ds", "split", "serie"],value_vars = cols,var_name = "serie1", value_name="values").rename(columns={"serie": "Equipo","serie1": "serie"}))
    out["serie"] =pd.Categorical(out["serie"], categories = cols, ordered = True)
    out = out.sort_values(["Equipo", "serie", "ds"],
                              kind ="stable").reset_index(drop=True)
    out["serie"]= out["serie"].astype(str)
    return out[["ds", "split", "Equipo", "serie", "values"]]



def _reconcile_all(yhat_matrix, residuals_df, equipos):
    Wm, _, Wm_shrink = compute_covariance_matrices(residuals_df) 
    S = summing_matrix(equipos)
    return mint_reconcile(yhat_matrix, Wm, S), mint_reconcile(yhat_matrix, Wm_shrink, S)


def _predict_matrix(df, m_total, models, equipos, regressors):
    """Base forecast matrix (1+n_equipos x n_dates) over ANY period (in-sample) or out-of-sample.
    Row0 = total (regressors averaged across equipos, same as top_down_total), then one row per equipo."""
    df = df.copy()
    df["ds"]  = pd.to_datetime(df["ds"])
    dates = pd.DatetimeIndex(sorted(df["ds"].unique()))
    rows=[]
    fut_tot = df.groupby("ds")[regressors].mean().reindex(dates).rename_axis("ds").reset_index()
    rows.append(m_total.predict(fut_tot)["yhat"].values)
    for eq in equipos:
        fut = (df[df["equipo"] == eq].drop_duplicates("ds").set_index("ds")
               .reindex(dates)[regressors].rename_axis("ds").                                                                   reset_index())
        rows.append(models[eq].predict(fut)["yhat"].values)
    return dates, np.vstack(rows)

def _load_residuals(path_residuals=None):
    path_residuals = path_residuals or os.path.join(OUTPUT_PATH, "residuals/residuals_df.csv")
    return pd.read_csv(path_residuals)

#-----------------------------------------------------------------------
# 1) TEST only -> long + wide        
#-----------------------------------------------------------------------

def fc_test(path_demanda, m_total, models, equipos, regressors, save=True):
    """
    Forecast of the test set (base, MinT, MinT-shrink)/
    Returns: results_df, yhat_matrix, Y_mint_shrink, total_pred, fc_long, fc_wide, (Y_mint)
    (same first four outputs as before, so existing callers keep working:
    long/wide tables and Y_mint are appended at the end)
    """
    path_fc = OUTPUT_PATH / "forecast"
    test = pd.read_csv(os.path.join(path_demanda, "test/test_demand.csv"))
    test_dates = pd.to_datetime(sorted(test["ds"].unique())) # same order as the Yhat columns
    residuals_df = _load_residuals()

    results_df, yhat_matrix, total_pred = fc_bottom_up_test(test_dates, test, m_total, models, equipos,
                                                            regressors)
    assert yhat_matrix.shape[1] == len(test_dates), (yhat_matrix.shape, len(test_dates))

    Y_mint, Y_mint_shrink = _reconcile_all(yhat_matrix, residuals_df, equipos)
    labels = ["total"] + list(equipos)

    # ---- date-labelled wide matrices (series x dates)
    yhat_df = pd.DataFrame(yhat_matrix, index = labels, columns = test_dates)
    yminT_df = pd.DataFrame(Y_mint, index = labels, columns = test_dates)
    yminT_shrink_df = pd.DataFrame(Y_mint_shrink, index = labels, columns = test_dates)

    #-----long + wide (dates as rows) with actuals and the 3 forecasts
    y_long = _actuals_long(test, equipos, regressors)
    fc_long, fc_wide = _build_tables(
        test_dates, labels, y_long,
        {"yhat": yhat_matrix, "yhat_mint": Y_mint, "yhat_mint_shrink": Y_mint_shrink})
    for c in ["yhat", "yhat_mint", "yhat_mint_shrink"]:
        fc_long[c.replace("yhat", "resid")] = fc_long["y"] - fc_long[c]
    _first = ["ds", "serie", "y", "yhat", "yhat_mint", "yhat_mint_shrink", "resid", "resid_mint", "resid_mint_shrink"]
    fc_long = fc_long[_first + [c for c in fc_long.columns if c not in _first]]
    fc_tableau = _tableau_long(fc_long, split = "test")

    if save:
        path_fc.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(os.path.join(path_fc, "fcProphet_top_down_long_dia_equipo.csv"), index = False)
        yhat_df.to_csv(path_fc / "Yhat_base.csv", index_label = "serie")
        yminT_df.to_csv(path_fc / "YminT_ols_cov.csv", index_label = "serie")
        yminT_shrink_df.to_csv(path_fc / "YminT_shrink.csv", index_label = "serie")
        fc_long.to_csv(path_fc / "fc_test_long.csv", index = False)
        fc_wide.to_csv(path_fc / "fc_test_wide.csv", index = False)
        fc_tableau.to_csv(os.path.join(path_fc,"fc_test_long_tableau.csv"),index = False)

    return results_df, yhat_matrix, Y_mint_shrink, total_pred, fc_long, fc_wide, Y_mint, fc_tableau

#--------------------------------------------------------------------------
# 2) FULL SERIES (train + validation + test): -> lonh + wide
#--------------------------------------------------------------------------
def fc_full(path_demanda, m_total, models, equipos, regressors, save = True):
    """
    Save as fc_test but over the whole history. Train/validation rows contain the IN-SAMPLE
    fitted values (the models were fit on train+val); test rows are the true out-of-sample
    forecast.
    The MinT reconciliation uses the same W (from the train+val residuals) for every period.
    Colum  'split' in ("train", "validation","test") lets colour/ out the plot.
    Returns: fc_long_full, fc_wide_full
    """
    path_fc = OUTPUT_PATH / "forecast"
    parts = {
        "train": pd.read_csv(os.path.join(path_demanda, "train/train_demand.csv")),
        "validation": pd.read_csv(os.path.join(path_demanda,"validation/validation_demand.csv")),
        "test":pd.read_csv(os.path.join(path_demanda, "test/test_demand.csv")),
    }
    for k,d in parts.items():
        d["split"] = k
    full = pd.concat(parts.values(), ignore_index = True)
    full["ds"] = pd.to_datetime(full["ds"])

    dates, yhat_matrix = _predict_matrix(full, m_total, models, equipos, regressors)
    residuals_df = _load_residuals()
    Y_mint, Y_mint_shrink = _reconcile_all(yhat_matrix, residuals_df, equipos)
    labels = ["total"] + list(equipos)

    y_long = _actuals_long(full, equipos, regressors)
    fc_long, fc_wide = _build_tables(
        dates, labels, y_long,
        {"yhat":yhat_matrix, "yhat_mint": Y_mint, "yhat_mint_shrink": Y_mint_shrink})

    # split label per date
    split_by_date = full.drop_duplicates("ds").set_index("ds")["split"]
    fc_long.insert(1, "split", fc_long["ds"].map(split_by_date))
    fc_wide.insert(1, "split", fc_wide["ds"].map(split_by_date))
    fc_tableau = _tableau_long(fc_long)

    if save:
        path_fc.mkdir(parents=True, exist_ok=True)
        fc_long.to_csv(path_fc / "fc_full_long.csv", index = False)
        fc_wide.to_csv(path_fc / "fc_full_wide.csv", index = False)
        fc_tableau.to_csv(path_fc / "fc_full_long_tableau.csv", index = False)

    return fc_long, fc_wide, fc_tableau
                                                                


#-----------------------------------------------------------------
# old version before 17-Dec-2026
#-----------------------------------------------------------------

#def fc_test( path_demanda, m_total, models, equipos, regressors):
#    path_test = os.path.join(path_demanda, "test/test_demand.csv")
#    test = pd.read_csv(path_test)
#    test_dates = pd.to_datetime(sorted(test["ds"].unique())) # same number of days as Yhat columns
#    path_residuals = os.path.join(OUTPUT_PATH,"residuals/residuals_df.csv")
#    path_fc_long_dia_equipo = os.path.join(OUTPUT_PATH,"forecast/fcProphet_top_dpwn_long_dia_equipo.csv")
#    path_fc = OUTPUT_PATH / "forecast"

#    residuals_df = pd.read_csv(path_residuals)

#    Wm, lw, Wm_shrink = compute_covariance_matrices(residuals_df)

#    S = summing_matrix(equipos)

#    results_df, yhat_matrix, total_pred = fc_bottom_up_test(test_dates, test, m_total, models, equipos, regressors)
#    Y_mint = mint_reconcile(yhat_matrix,Wm,S)
#    Y_mint_shrink = mint_reconcile(yhat_matrix,Wm_shrink,S)

#    assert yhat_matrix.shape[1] == len(test_dates), (yhat_matrix.shape, len(test_dates))
#    labels = ["total"] + list(equipos)

#    yhat_df = pd.DataFrame(yhat_matrix, index = labels, columns = test_dates)
#    yminT_df = pd.DataFrame(Y_mint, index = labels, columns = test_dates)
#    yminT_shrink_df = pd.DataFrame(Y_mint_shrink, index = labels, columns = test_dates)
     
#    results_df.to_csv(path_fc_long_dia_equipo, index = False)
#    yminT_df.to_csv(path_fc / "YminT_ols_cov.csv", index_label = "serie")
#    yminT_shrink_df.to_csv(path_fc / "YminT_shink.csv", index_label = "serie")

#    return results_df, yhat_matrix, Y_mint_shrink, total_pred
