"""
Hospital bed occupancy forecasting research prototype.
IMPORTANT: Included CSV is synthetic simulation data, not clinical observations.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def load_daily(path):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    required = {"date","admissions","discharges","occupancy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")
    if not df["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Daily series has gaps; resolve before modeling.")
    return df

def make_supervised(df, horizon, event_features=True):
    d=df.copy().reset_index(drop=True)
    f={}
    for col in ["occupancy"]:
        for lag in [1,2,3,7,14,21,28]:
            f[f"{col}_lag{lag}"]=d[col].shift(lag)
        for w in [7,14,28]:
            f[f"{col}_rollmean{w}"]=d[col].shift(1).rolling(w).mean()
            f[f"{col}_rollstd{w}"]=d[col].shift(1).rolling(w).std()
    if event_features:
        for col in ["admissions","discharges"]:
            for lag in [1,2,3,7,14]:
                f[f"{col}_lag{lag}"]=d[col].shift(lag)
            for w in [7,14]:
                f[f"{col}_rollmean{w}"]=d[col].shift(1).rolling(w).mean()
    f["dow_origin"]=d.date.dt.dayofweek
    f["month_origin"]=d.date.dt.month
    target_date=d.date.shift(-horizon)
    f["dow_target"]=target_date.dt.dayofweek
    f["month_target"]=target_date.dt.month
    out=pd.DataFrame(f)
    out["target"]=d.occupancy.shift(-horizon)
    out["origin_date"]=d.date
    out["target_date"]=target_date
    return out.dropna().reset_index(drop=True)

def evaluate(y, pred, peak_threshold):
    y=np.asarray(y); pred=np.asarray(pred)
    peak=y>=peak_threshold
    pred_peak=pred>=peak_threshold
    return {
        "MAE_beds": mean_absolute_error(y,pred),
        "RMSE_beds": mean_squared_error(y,pred)**0.5,
        "WAPE_percent": np.abs(y-pred).sum()/np.abs(y).sum()*100,
        "peak_recall_at_train_p90": (np.sum(peak & pred_peak)/np.sum(peak)) if np.sum(peak) else np.nan
    }

def run(path, output_dir):
    df=load_daily(path)
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; pred_rows=[]
    for h in [1,3,7]:
        for variant,use_events in [("occupancy_only",False),("event_augmented",True)]:
            s=make_supervised(df,h,use_events)
            n=len(s); tr=int(.70*n); va=int(.85*n)
            cols=[c for c in s.columns if c not in {"target","origin_date","target_date"}]
            Xtr=s.loc[:tr-1,cols]; ytr=s.loc[:tr-1,"target"]
            Xte=s.loc[va:,cols]; yte=s.loc[va:,"target"]
            models={
                "RandomForest":RandomForestRegressor(n_estimators=250,max_depth=10,min_samples_leaf=3,random_state=42,n_jobs=-1),
                "HistGradientBoosting":HistGradientBoostingRegressor(max_iter=180,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=42)
            }
            thr=float(ytr.quantile(.90))
            # persistence baseline
            origin=df.set_index("date").reindex(s.loc[va:,"origin_date"])["occupancy"].to_numpy()
            rows.append({"horizon_days":h,"feature_set":variant,"model":"Persistence",**evaluate(yte,origin,thr),"n_test":len(yte)})
            for name,m in models.items():
                m.fit(Xtr,ytr); p=m.predict(Xte)
                rows.append({"horizon_days":h,"feature_set":variant,"model":name,**evaluate(yte,p,thr),"n_test":len(yte)})
                pred_rows += [{"horizon_days":h,"feature_set":variant,"model":name,"target_date":dt,"actual":a,"prediction":b} for dt,a,b in zip(s.loc[va:,"target_date"],yte,p)]
    pd.DataFrame(rows).to_csv(output_dir/"model_comparison.csv",index=False)
    pd.DataFrame(pred_rows).to_csv(output_dir/"test_predictions.csv",index=False)
    return pd.DataFrame(rows)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/synthetic_daily_occupancy.csv")
    ap.add_argument("--output",default="results")
    args=ap.parse_args()
    print(run(args.data,args.output).to_string(index=False))
