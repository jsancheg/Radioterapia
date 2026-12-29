from IPython.testing.plugin.simplevars import x
import pandas as pd
import numpy as np
#from numpy.f2py.crackfortran import l
from numpy.linalg import inv
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.covariance import LedoitWolf
from itertools import product


def _result_frame(inputs, pred, regressors, serie, y = None, effects = False):
    """ One tidy frame per series: ds, equipo, <regressors>, y, yhat,y yhat_lower, yhat_upper, residual.

    - Regressor values come from 'inputs' (what was fed to Prophet), NOT from 'pred':
      in Prophet's output a column named like a regressor (e.g pred["capacidad"]) is that
      regressor's EFFECT on y, not is value.
    - yhat is joined on ds (Prophet sort its output by ds), so rows never get misalligned.
    - effects =  true adds <regressors>_effect columns (contribution of each regressor to yhat)  

    """
    out = inputs[["ds"] + list(regressors)].rest_index(drop=True).copy()
    out["ds"] = pd.to_datetime(out["ds"])
    out.insert(1, "equipo", serie)
    if y is not None:
        out["y"] = np.asarray(y, dtype=float)
    keep = ["ds", "yhat", "yhat_lower", "yhat_upper"]
    p = pred[keep].copy()
    if effects:
        p = p.join(pred[list(regressors)].add_suffix("effect"))
    p["ds"] = pd.to_datetime(p["ds"])
    out = out.merge(p, on="ds", how="left", validate = "one_to_one")
    if y is not None:
        out.insert(out.columns.get_loc("yhat_upper") + 1 , "residual", out["y"] - out["yhat"])
    return out



def fit_predict_prophet(train, val, params):

    regressors = [c for c in train.columns if c not in ['ds','y','equipo']]

    m = Prophet(
        weekly_seasonality = True,
        **params
    )

    for r in regressors:
        m.add_regressor(r)

    m.fit(train)

    forecast = m.predict(val)

    return forecast["yhat"].values


def tune_total(train, val, regressors, param_grid):
    train_total = train.groupby("ds")["y"].sum().reset_index()
    val_total = val.groupby("ds")["y"].sum().reset_index()

    train_reg = train.groupby("ds")[regressors].mean().reset_index()
    val_reg = val.groupby("ds")[regressors].mean().reset_index()

    train_total = train_total.merge(train_reg, on = "ds")
    val_total = val_total.merge(val_reg, on = "ds")

    best_params = None
    best_rmse = np.inf

    for cps,sps in product(
        param_grid["changepoint_prior_scale"],
        param_grid["seasonality_prior_scale"]
    ):
        params = {
            "changepoint_prior_scale":cps,
            "seasonality_prior_scale":sps
        }

        pred = fit_predict_prophet(train_total, val_total, params)

        rmse = np.sqrt(mean_squared_error(val_total["y"], pred))

        if rmse < best_rmse:
            best_rmse = rmse
            best_params = params

    return best_params


#def bottom_up_models(train_full, best_params, regressors, equipos):

def bottom_up_models(train_full, best_params, regressors, equipos, effects = False):
    import pandas as pd
    from prophet import Prophet

    models={}
    residuals=[]
    results=[]

    for eq in equipos:
        df_eq = train_full[train_full["equipo"] == eq].copy()

        # Prophet expexts ds, y + regressors
        df_model = df_eq[["ds","y"] + regressors].sort_values("ds").reset_index(drop = True)

        print(df_model.columns)

        m = Prophet(weekly_seasonality=True, **best_params)


        for r in regressors:
            m.add_regressor(r)

        m.fit(df_model)

        pred = m.predict(df_model)

        res = df_model["y"].values - pred["yhat"].values

        # Store residuals
        residuals.append(res)

        # Store model
        models[eq] = m

        # Build output dataframe
        #df_result = pd.DataFrame({
        #    "ds":df_model["ds"].values,
        #    "equipo":eq,
        #    "festivo":df_model["festivo"].values,
        #    "fin_de_semana":df_model["fin_de_semana"].values,
        #    "control_de_calidad":df_model["control_de_calidad"].values,
        #    "falla": df_model["falla"].values,
        #   "mantenimiento": df_model["mantenimiento"].values,
        #    "capacidad":df_model["capacidad"].values,
        #    "y": df_model["y"].values,
        #    "yhat": pred["yhat"].values,
        #    "residual":res
        #})

        df_result =  _result_frame(df_model, pred, regressors, eq,  y= df_model["y"], effects = effects)

        results.append(df_result)


    #combine all equipment
    results_df = pd.concat(results, ignore_index = True)
    results_df["yhat"] = results_df["yhat"].clip(lower = 0)
    results_df["residual"] = results_df["y"] - results_df["yhat"]

    return models, residuals, results_df

#def top_down_total(train_full, best_params, regressors):

def top_down_total(train_full, best_params, regressors, effects = False):
    train_full = train_full.copy()
    train_full["ds"] = pd.to_datetime(train_full["ds"])

    train_total = train_full.groupby("ds")["y"].sum().reset_index()
    train_reg = train_full.groupby("ds")[regressors].mean().reset_index()

    train_total = train_total.merge(train_reg, on = "ds")

    m_total = Prophet(weekly_seasonality=True, **best_params)

    for r in regressors:
        m_total.add_regressor(r)

    m_total.fit(train_total)

    pred_total_train = m_total.predict(train_total)

#    train_total_1 = (train_full.groupby("ds", as_index = False)['y'].sum())
    df_compare = _result_frame(train_total, pred_total_train, regressors, "total",
                               y = train_total["y"], effects=effects)


    df_compare["yhat"] = df_compare["yhat"].clip(lower = 0)
    df_compare["residuals"] = df_compare["y"] - df_compare["yhat"]

    res_total = train_total["y"].values - pred_total_train["yhat"].values

    return pred_total_train, df_compare, res_total, m_total


def cal_residual_matrix(res_total, residuals_ds_equipos, equipos):
    # equipos: it is a numpy array containing the names of the equipos
    labels = ["total"] + list(equipos)
    residual_matrix = np.vstack([res_total] + residuals_ds_equipos)
    residual_matrix = np.nan_to_num(residual_matrix, nan = 0.0)

    df_residuals = pd.DataFrame(residual_matrix, index = labels)
    return residual_matrix, df_residuals


def compute_covariance_matrices(residual_df):
    W = np.cov(residual_df)
    W += np.eye(W.shape[0]) * 1e-6

    lw = LedoitWolf()
    W_shrink = lw.fit(residual_df.T).covariance_
    return W, lw, W_shrink

def summing_matrix(equipos):
    n = len(equipos)
    S = np.vstack(
        [np.ones((1,n)),
            np.eye(n)])
    return S


def fc_bottom_up_test(test_dates, test, m_total, models, equipos, regressors,
                      include_total=True, effects=False):
    """results_df: ds, equipo, <regressors>, y, yhat, yhat_lower, yhat_upper, residual
     (+ <regressor>_effect if effects=True). With include_total = True it also has the
      'total' rows: y = sum of equipos, regressors = mean across equipos (what m_total sees). """
    #h = len(test_dates)
    bottom = []
    results = []

    for eq in equipos:
        df_eq = test[test["equipo"] == eq].sort_values("ds").reset_index(drop = True)
        future = df_eq[["ds"] + regressors]
        pred = models[eq].predict(future)
        bottom.append(pred["yhat"].values)

        results.append(_result_frame(future, pred, regressors, eq, y = df_eq["y"], effects = effects))

    bottom = np.array(bottom)
    # total forecast
    future_total = test.groupby("ds")[regressors].mean().reset_indes()
    pred_total = m_total.predict(future_total)
    total_pred = pred_total["yhat"].values

    if include_total:
        y_total = test.groupby("ds")["y"].sum().reindex(future_total)["ds"].values
        results.insert(0, _result_frame(future_total, pred_total, regressors, "total",
                                        y = y_total, effects=effects))



    #combine all equipment
    results_df = pd.concat(results, ignore_index = True)

    # Stack
    yhat_matrix = np.vstack([total_pred, bottom])

    return  results_df, yhat_matrix, total_pred


def mint_reconcile(Yhat, W, S):

    P = S @ inv(S.T @ inv(W) @ S) @ (S.T @ inv(W))
    Ytilde = np.zeros_like(Yhat)

    for t in range(Yhat.shape[1]):
        Ytilde[:, t] = P @ Yhat[:, t]

    return Ytilde


