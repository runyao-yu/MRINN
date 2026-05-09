from huggingface_hub import hf_hub_download

import holidays
import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from typing import List, Tuple, Dict
from sklearn.preprocessing import RobustScaler

import holidays

def load_data(
    repo_id="RunyaoYu/Imbalance",
    filename="imbalance_data.csv",
    download=True
):

    if download:
        csv_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    else:
        csv_path = filename

    df = pd.read_csv(csv_path, index_col=0)

    # Convert to datetime (if not already)
    df["Time [UTC] start"] = pd.to_datetime(df["Time [UTC] start"], errors ="coerce", utc=True)
    df["Time [UTC] end"] = pd.to_datetime(df["Time [UTC] end"], errors ="coerce", utc=True)

    # convert to Europe/Vienna for local calendar features
    ts = df["Time [UTC] start"].dt.tz_convert("Europe/Vienna")
    df["quarter_hour_of_day"] = (ts.dt.hour * 4 + (ts.dt.minute // 15)).astype("int16")
    df["day_of_week"] = ts.dt.dayofweek.astype("int8")
    df["month_of_year"] = ts.dt.month.astype("int8")
    at_holidays = holidays.country_holidays("AT")
    df["is_holiday_AT"] = ts.dt.date.map(lambda d: int(d in at_holidays)).astype("int8")

    # Remove Unnamed Columns (if any)
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]

    return df


def load_data(feats_prices, feats_capacities, feats_volume, label, path):

    time_cols = ["Time [UTC] start", "Time [UTC] end"]
    feats = feats_prices + feats_capacities + feats_volume
    #wanted_cols = time_cols + feats + label

    # read data
    regelzonen_data = pd.read_csv(path, parse_dates=time_cols)

    # preprocess data
    regelzonen_data.rename(columns={"P_VoAA_pos": "P_aFRR_pos_MOL", "P_VoAA_neg": "P_aFRR_neg_MOL"}, inplace=True)
    regelzonen_data["L_DA"] = 0

    return regelzonen_data, feats


def split_data(df, train_range, val_range, test_range):

    s_tr, e_tr = pd.to_datetime(train_range[0]), pd.to_datetime(train_range[1])
    s_va, e_va = pd.to_datetime(val_range[0]),   pd.to_datetime(val_range[1])
    s_te, e_te = pd.to_datetime(test_range[0]),  pd.to_datetime(test_range[1])

    # Halb-offene Filter (Start inkl., Ende exkl.)
    m_tr = (df["Time [UTC] start"] >= s_tr) & (df["Time [UTC] start"] < e_tr)
    m_va = (df["Time [UTC] start"] >= s_va) & (df["Time [UTC] start"] < e_va)
    m_te = (df["Time [UTC] start"] >= s_te) & (df["Time [UTC] start"] < e_te)

    return df.loc[m_tr].copy(), df.loc[m_va].copy(), df.loc[m_te].copy()


def make_shifts(df: pd.DataFrame, cols: List[str], shifts: List[int]) -> pd.DataFrame:

    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        for L in shifts:
            if L > 0:
                out[f"{c}_lag{L}"] = out[c].shift(L)
            elif L <= 0:
                out[f"{c}_lead{-L}"] = out[c].shift(L)
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:

    out = df.copy()

    if not is_datetime64_any_dtype(out["Time [UTC] start"]):
        out["Time [UTC] start"] = pd.to_datetime(out["Time [UTC] start"], utc=True)

    out["hour"] = out["Time [UTC] start"].dt.hour.astype(float)  
    out["dayofweek"] = out["Time [UTC] start"].dt.dayofweek.astype(float) # 0=Mo, 1=Tue, ..., 6=Sun
    out["month"] = out["Time [UTC] start"].dt.month.astype(float)
    out["isweekend"] = out["dayofweek"].isin([5, 6]).astype(float)

    region_holidays = holidays.country_holidays("AT")
    out["isholiday"] = out["Time [UTC] start"].dt.date.astype("datetime64[ns]").isin(region_holidays).astype(float)

    return out


def shift_data(df_train, df_val, df_test,
               target_col, lag_feature_cols, lead_feature_cols,
               lags, leads, want_time_features=False
               ):

    # Creates l-Lags on feature_cols for l in lags
    tr_lag = make_shifts(df_train, lag_feature_cols, lags)
    va_lag = make_shifts(df_val,   lag_feature_cols, lags)
    te_lag = make_shifts(df_test,  lag_feature_cols, lags)
    lag_cols = [f"{c}_lag{L}" for c in lag_feature_cols for L in lags]

    tr_lead = make_shifts(df_train, lead_feature_cols, leads)
    va_lead = make_shifts(df_val, lead_feature_cols, leads)
    te_lead = make_shifts(df_test, lead_feature_cols, leads)
    lead_cols = [f"{c}_lead{-L}" for c in lead_feature_cols for L in leads]

    shifted_train = pd.concat([tr_lag, tr_lead], axis=1)
    shifted_val = pd.concat([va_lag, va_lead], axis=1)
    shifted_test = pd.concat([te_lag, te_lead], axis=1)

    # Drop duplicated columns, keeping the first occurrence
    shifted_train = shifted_train.loc[:, ~shifted_train.columns.duplicated(keep="first")]
    shifted_val = shifted_val.loc[:, ~shifted_val.columns.duplicated(keep="first")]
    shifted_test = shifted_test.loc[:, ~shifted_test.columns.duplicated(keep="first")]

    # Adding Time Features, if wanted
    time_feats = []     # initialisation
    if want_time_features:
        shifted_train = add_time_features(shifted_train)
        shifted_val = add_time_features(shifted_val)
        shifted_test = add_time_features(shifted_test)

        time_feats = ["hour", "dayofweek", "month", "isweekend", "isholiday"]

    # Building List of Features
    feature_names = lag_cols + lead_cols + time_feats
    needed_features = feature_names + [target_col, "Time [UTC] start"]

    # Dropping Rows with Nan, Obtain only needed Columns
    shifted_train = shifted_train[needed_features].dropna().copy()
    shifted_val = shifted_val[needed_features].dropna().copy()
    shifted_test = shifted_test[needed_features].dropna().copy()

    return shifted_train, shifted_val, shifted_test, feature_names



def scale_data(shifted_train, shifted_val, shifted_test, 
               feature_names, target_col
               ):


    Xtr = shifted_train[feature_names].to_numpy(dtype=float)
    Xva = shifted_val[feature_names].to_numpy(dtype=float)
    Xte = shifted_test[feature_names].to_numpy(dtype=float)

    ytr = shifted_train[target_col].to_numpy(dtype=float).reshape(-1, 1)
    yva = shifted_val[target_col].to_numpy(dtype=float).reshape(-1, 1)
    yte = shifted_test[target_col].to_numpy(dtype=float).reshape(-1, 1)

    # X scaler
    x_scaler = RobustScaler().fit(Xtr)
    Xtr_s = x_scaler.transform(Xtr)
    Xva_s = x_scaler.transform(Xva)
    Xte_s = x_scaler.transform(Xte)

    # y scaler
    y_scaler = RobustScaler().fit(ytr)
    ytr_s = y_scaler.transform(ytr).ravel()
    yva_s = y_scaler.transform(yva).ravel()
    yte_s = y_scaler.transform(yte).ravel()
    
    X_train = pd.DataFrame(Xtr_s, columns=feature_names)
    y_train = pd.DataFrame(ytr_s, columns=target_col)
    X_val = pd.DataFrame(Xva_s, columns=feature_names)
    y_val = pd.DataFrame(yva_s, columns=target_col)
    X_test = pd.DataFrame(Xte_s, columns=feature_names)
    y_test = pd.DataFrame(yte_s, columns=target_col)

    return X_train, X_val, X_test, y_train, y_val, y_test, y_scaler



def scale_param(df_train, feats_category, param_dict_category):

    stacked = pd.concat([df_train[col] for col in feats_category], axis = 0, ignore_index=True).to_numpy().reshape(-1,1)
    scaler = RobustScaler().fit(stacked)
    scaled_params = {}

    for key, value in param_dict_category.items():
        scaled_value = scaler.transform(np.array([[value]], dtype=float))[0,0]
        scaled_params[key] = float(scaled_value)
    return scaled_params, scaler



def scaled_params(df_train, feats_prices, feats_capacities):
    param_prices = {
        "C1": 5,
        "C2": 10,
        "C3": 15,
        "C10": 1000
    }

    param_capacities = {
        "C4": 50,
        "C5": 200,
        "C6": 200,
        "C7": 200,
        "C8": 800,
        "C9": 1000,
    }


    scaled_param_prices, scaler_param_prices = scale_param(df_train, feats_prices, param_prices)
    scaled_param_capacities, scaler_param_capacities = scale_param(df_train, feats_capacities, param_capacities)

    C0 = 0.1
    C1 = scaled_param_prices["C1"]
    C2 = scaled_param_prices["C2"]
    C3 = scaled_param_prices["C3"]
    C10 = scaled_param_prices["C10"]

    C4 = scaled_param_capacities["C4"]
    C5 = scaled_param_capacities["C5"]
    C6 = scaled_param_capacities["C6"]
    C7 = scaled_param_capacities["C7"]
    C8 = scaled_param_capacities["C8"]
    C9 = scaled_param_capacities["C9"]

    return C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, scaler_param_prices, scaler_param_capacities