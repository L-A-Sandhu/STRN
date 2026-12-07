from pathlib import Path
from typing import NamedTuple
import numpy as np
import pandas as pd

INPUT_COLUMNS = ("Year", "Month", "Day", "Hour", "Minute", "Wind_Speed_C")
TARGET_COLUMN = "Wind_Speed_C"


class WindData(NamedTuple):
    X_train: np.ndarray
    Y_train: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray
    X_valid: np.ndarray
    Y_valid: np.ndarray
    Min: float
    Max: float


class WindDatasetLoader:
    """Load all datasets in one call, returning separate arrays per identifier.

    Each scaler is fitted to its own site first80% rows.
    normalization="shared" retains the pooled scaler for TPE.
    Each feature's bounds are expanded:
        lower = training_min - margin*abs(training_min)
        upper = training_max + margin*abs(training_max)
    Default margin=.10. Only the Wind_Speed_C bounds are returned as Min/Max.
    All six input features are scaled, in the documented column order.
    Values outside training bounds are not clipped.

    Features with zero-width bounds normalize to0 (e.g. Minute=0).
    Calendar timestamps validate hourly continuity; they are not reordered.
    Returned arrays are float32 and can be fed directly into TensorFlow/Keras.
    Files, feature bounds and per-file sample slices remain available on this
    loader as files_, feature_min_, feature_max_, dataset_info_.
    """
    def __init__(self, dataset_dir=None, lookback=96, horizon=12, stride=12, margin=.10, normalization="per_site"):
        self.dataset_dir = (Path(dataset_dir).expanduser().resolve() if dataset_dir is not None
                            else Path(__file__).resolve().parents[2]/"datasets")
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.stride = int(stride)
        self.margin = float(margin)
        if normalization not in ("per_site","shared"):
            raise ValueError("normalization must be per_site or shared")
        self.normalization = normalization
        if self.lookback < 1 or self.horizon < 1:
            raise ValueError("lookback and horizon must be positive.")
        if self.stride < self.horizon:
            raise ValueError("stride must be at least horizon so target windows do not overlap.")
        if not np.isfinite(self.margin) or self.margin < 0:
            raise ValueError("margin must be finite and nonnegative.")

    def _read(self, path):
        try:
            frame = pd.read_csv(path, usecols=list(INPUT_COLUMNS))
            values = frame.loc[:, list(INPUT_COLUMNS)].to_numpy(dtype=np.float64)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path.name}: expected numeric columns {INPUT_COLUMNS}: {error}") from error
        if not np.isfinite(values).all():
            raise ValueError(f"{path.name}: missing or nonfinite input values.")
        calendar = values[:, :5]
        if not np.equal(calendar, np.floor(calendar)).all():
            raise ValueError(f"{path.name}: calendar fields must be integers.")
        try:
            times = pd.to_datetime(pd.DataFrame(calendar.astype(np.int64),
                                   columns=["year", "month", "day", "hour", "minute"]), errors="raise")
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{path.name}: invalid calendar timestamps: {error}") from error
        # to_datetime can carry over values such as hour24; reject these explicitly.
        if (np.any((calendar[:, 3] < 0) | (calendar[:, 3] > 23)) or
                np.any((calendar[:, 4] < 0) | (calendar[:, 4] > 59))):
            raise ValueError(f"{path.name}: Hour/Minute values outside valid ranges.")
        delta = times.diff().iloc[1:]
        if not delta.eq(pd.Timedelta(hours=1)).all():
            bad = int(np.flatnonzero(~delta.eq(pd.Timedelta(hours=1)).to_numpy())[0])+1
            raise ValueError(f"{path.name}: rows {bad-1} and {bad} are not consecutive hours; no sorting or gap filling is performed.")
        return values

    def _origins(self, n, grid_offset=0):
        train_end = int(.8*n)
        valid_end = int(.9*n)
        boundaries = {"train": (self.lookback, train_end),
                      "valid": (max(train_end, self.lookback), valid_end),
                      "test": (max(valid_end, self.lookback), n)}
        # Each split joins the SAME grid; never restart the stride at a boundary.
        # Targets stay inside raw-row split boundaries, while X can use past rows.
        origins = {name: np.arange(start+(grid_offset-start)%self.stride,
                                   end-self.horizon+1,self.stride,dtype=np.int64)
                   for name,(start,end) in boundaries.items()}
        return train_end, valid_end, origins

    def load(self):
        """Return {identifier: WindData}, e.g. results["cp_0342"].X_train.

        Each call reads all *.csv files (sorted by filename), validates their
        timelines, fits training-only scaling, and returns separate arrays.
        The original CSV files are never changed. Data are not shuffled.
        """
        self.files_ = tuple(sorted(self.dataset_dir.glob("*.csv")))
        if not self.files_:
            raise FileNotFoundError(f"No CSV files found in {self.dataset_dir}")
        datasets = []
        lower = np.full(len(INPUT_COLUMNS), np.inf)
        upper = np.full(len(INPUT_COLUMNS), -np.inf)
        identifiers = set()
        for path in self.files_:
            identifier = "_".join(path.stem.split("_")[:2])
            if identifier in identifiers:
                raise ValueError(f"Duplicate dataset identifier: {identifier}")
            identifiers.add(identifier)
            values = self._read(path)
            year,month,day,hour,minute=map(int,values[0,:5])
            first_time=pd.Timestamp(year=year,month=month,day=day,hour=hour,minute=minute)
            epoch_hour=first_time.value//pd.Timedelta(hours=1).value
            grid_offset=int(-epoch_hour%self.stride)
            train_end, valid_end, origins = self._origins(len(values),grid_offset)
            if any(len(indices) == 0 for indices in origins.values()):
                raise ValueError(f"{path.name}: not enough rows for at least one complete window in each 80/10/10 split.")
            train = values[:train_end]
            lower = np.minimum(lower, train.min(axis=0))
            upper = np.maximum(upper, train.max(axis=0))
            datasets.append((path, values, train_end, valid_end, origins))
        self.training_min_ = lower.copy()
        self.training_max_ = upper.copy()
        self.feature_min_ = lower-self.margin*np.abs(lower)
        self.feature_max_ = upper+self.margin*np.abs(upper)
        span = self.feature_max_-self.feature_min_
        self._scale_ = np.where(span > 0, span, 1.)
        target = INPUT_COLUMNS.index(TARGET_COLUMN)
        self.Min = float(self.feature_min_[target])
        self.Max = float(self.feature_max_[target])
        if self.Max <= self.Min:
            raise ValueError("Wind_Speed_C normalization bounds have zero width. Check training data/margin.")
        results = {}
        history_lags = np.arange(-self.lookback, 0, dtype=np.int64)
        leads = np.arange(self.horizon, dtype=np.int64)
        self.dataset_info_ = []
        self.site_scalers_ = {}
        for path, values, train_end, valid_end, origins in datasets:
            identifier = "_".join(path.stem.split("_")[:2])
            feature_min,feature_max=self.feature_min_,self.feature_max_
            if self.normalization=="per_site":
                train=values[:train_end]
                raw_min,raw_max=train.min(axis=0),train.max(axis=0)
                feature_min=raw_min-self.margin*np.abs(raw_min)
                feature_max=raw_max+self.margin*np.abs(raw_max)
            scale=np.where(feature_max>feature_min,feature_max-feature_min,1.)
            lo,hi=float(feature_min[target]),float(feature_max[target])
            if hi<=lo:raise ValueError(f"{identifier}: zero-width wind scaling bounds")
            self.site_scalers_[identifier]={"feature_min":feature_min.copy(),"feature_max":feature_max.copy(),"Min":lo,"Max":hi}
            scaled = ((values-feature_min)/scale).astype(np.float32)
            arrays = {}
            info = {"id": identifier, "file": str(path), "rows": len(values), "train_end": train_end,
                    "valid_end": valid_end, "samples": {}, "origins": {}}
            for split, indices in origins.items():
                x = scaled[indices[:, None]+history_lags[None, :]]
                y = scaled[indices[:, None]+leads[None, :], target]
                arrays[split] = (x, y)
                info["samples"][split] = slice(0, len(indices))
                info["origins"][split] = indices
            results[identifier] = WindData(*arrays["train"], *arrays["test"],
                                          *arrays["valid"], lo, hi)
            info.update(Min=lo,Max=hi,feature_min=feature_min.tolist(),feature_max=feature_max.tolist())
            info["forecast_grid"]={"anchor":"shared epoch-hour grid; default 00:00/12:00",
                "stride_hours":self.stride,
                "forecast_start_hours":{split:np.unique(values[ix,3]).astype(int).tolist() for split,ix in origins.items()},
                "first_origin":{split:int(ix[0]) for split,ix in origins.items()},
                "leading_skipped_rows":{"train":int(origins["train"][0]-self.lookback),
                    "valid":int(origins["valid"][0]-train_end),"test":int(origins["test"][0]-valid_end)}}
            self.dataset_info_.append(info)
        if self.normalization=="per_site":
            self.Min={site:s["Min"] for site,s in self.site_scalers_.items()}
            self.Max={site:s["Max"] for site,s in self.site_scalers_.items()}
        return results

    def load_data(self):
        """Alias for load()."""
        return self.load()

    def __call__(self):
        return self.load()

    def inverse_transform(self, normalized_wind, site=None):
        """Denormalize Wind_Speed_C predictions/targets of any array shape."""
        if not hasattr(self, "Min"):
            raise RuntimeError("Call load() before inverse_transform().")
        if self.normalization=="per_site":
            if site not in self.site_scalers_:
                raise ValueError("Provide the site identifier for per-site inverse scaling")
            scaler=self.site_scalers_[site]
            return np.asarray(normalized_wind,dtype=np.float64)*(scaler["Max"]-scaler["Min"])+scaler["Min"]
        return np.asarray(normalized_wind, dtype=np.float64)*(self.Max-self.Min)+self.Min


if __name__ == "__main__":
    datasets = WindDatasetLoader().load()
    for identifier, data in datasets.items():
        print(identifier, {name: array.shape for name, array in zip(WindData._fields[:6], data[:6])})
