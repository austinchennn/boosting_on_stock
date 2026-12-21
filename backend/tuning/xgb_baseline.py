"""
XGBoost 默认参数对照，由 run_tuning.py 以子进程调用。

单独成文件且不导入 lightgbm：macOS 上两个库各带一份 OpenMP，同进程加载会死锁或崩溃。
用法：python xgb_baseline.py <cache_dir>
读入 cache_dir 下的 xgb_train.parquet / xgb_test.parquet，写出 xgb_pred.npy 和 xgb_fit_seconds.txt。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

TARGET = "y_ret_5"
PARAMS = dict(objective="reg:squarederror", learning_rate=0.05, n_estimators=300, max_depth=6,
              subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=16)

cache = Path(sys.argv[1])
train = pd.read_parquet(cache / "xgb_train.parquet")
test = pd.read_parquet(cache / "xgb_test.parquet")
feats = [c for c in train.columns if c != TARGET]
t0 = time.time()
model = xgb.XGBRegressor(**PARAMS).fit(train[feats], train[TARGET])
(cache / "xgb_fit_seconds.txt").write_text(f"{time.time() - t0:.1f}")
np.save(cache / "xgb_pred.npy", model.predict(test[feats]))
