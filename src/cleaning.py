"""Data cleaning, covariate imputation, and leak-free target outlier filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge


DROP_TOXIC_COLUMNS = ("quote_signal",)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with parsed calendar attributes and quarter-end distance."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["date_str"] = dt.dt.strftime("%Y-%m-%d")
    out["date_dt"] = dt
    out["month"] = dt.dt.month
    out["doy"] = dt.dt.dayofyear
    out["dow"] = dt.dt.dayofweek
    q_end = dt.dt.to_period("Q").dt.end_time.dt.normalize()
    out["days_to_qend"] = (q_end - dt).dt.days.astype(float)
    return out


@dataclass
class CovariateCleaner:
    """Fits covariate statistics on training inputs (and known date market inputs) only."""

    weight_median: float
    mi_mean: float
    mi_trend_model: Ridge
    daily_mi_map: dict[str, float]
    city_coords: dict[str, tuple[float, float]]

    @staticmethod
    def _mi_curve_features(doy: np.ndarray) -> np.ndarray:
        t = doy / 365.0
        th = 2.0 * np.pi * t
        return np.column_stack([t, np.sin(th), np.cos(th), np.sin(2 * th), np.cos(2 * th)])

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        reference_mi_dfs: Optional[Iterable[pd.DataFrame]] = None,
    ) -> "CovariateCleaner":
        """Fit weight median, daily market_index lookup, and city coordinate lookup."""
        tr = add_calendar_features(train_df)
        weight_median = float(tr["weight"].abs().median())
        mi_mean = float(tr["market_index"].mean())

        coord_frames = [
            tr[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            ),
            tr[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            ),
        ]

        frames = [tr[["date_str", "doy", "market_index"]]]
        if reference_mi_dfs is not None:
            for ref in reference_mi_dfs:
                if "market_index" in ref.columns:
                    r = add_calendar_features(ref)
                    frames.append(r[["date_str", "doy", "market_index"]])
                if {"pickup", "pickup_lat", "pickup_lon"}.issubset(ref.columns):
                    coord_frames.append(
                        ref[["pickup", "pickup_lat", "pickup_lon"]].rename(
                            columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                        )
                    )
                if {"delivery", "delivery_lat", "delivery_lon"}.issubset(ref.columns):
                    coord_frames.append(
                        ref[["delivery", "delivery_lat", "delivery_lon"]].rename(
                            columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
                        )
                    )

        all_coords = pd.concat(coord_frames, ignore_index=True).groupby("city", as_index=False).first()
        city_coords = {
            row["city"]: (float(row["lat"]), float(row["lon"])) for _, row in all_coords.iterrows()
        }

        all_mi = pd.concat(frames, ignore_index=True)
        daily = (
            all_mi.groupby("date_str", as_index=False)
            .agg(mi=("market_index", "mean"), doy=("doy", "first"))
            .dropna(subset=["mi"])
        )
        daily_mi_map = dict(zip(daily["date_str"], daily["mi"].astype(float)))
        mi_trend_model = Ridge(alpha=1.0).fit(
            cls._mi_curve_features(daily["doy"].to_numpy(dtype=float)),
            daily["mi"].to_numpy(dtype=float),
        )
        return cls(
            weight_median=weight_median,
            mi_mean=mi_mean,
            mi_trend_model=mi_trend_model,
            daily_mi_map=daily_mi_map,
            city_coords=city_coords,
        )

    def transform(self, df: pd.DataFrame, split_daily_from_self: bool = True) -> pd.DataFrame:
        """Apply sign repair, missingness indicators, coordinate lookup, and EIV MI split."""
        out = add_calendar_features(df)
        if "pickup_lat" not in out.columns:
            out["pickup_lat"] = out["pickup"].map(lambda c: self.city_coords[c][0])
            out["pickup_lon"] = out["pickup"].map(lambda c: self.city_coords[c][1])
        if "delivery_lat" not in out.columns:
            out["delivery_lat"] = out["delivery"].map(lambda c: self.city_coords[c][0])
            out["delivery_lon"] = out["delivery"].map(lambda c: self.city_coords[c][1])

        out["weight_neg"] = (out["weight"] < 0).astype(float)
        out["weight_isna"] = out["weight"].isna().astype(float)
        out["weight_clean"] = out["weight"].abs().fillna(self.weight_median).astype(float)

        date_map = dict(self.daily_mi_map)
        has_mi = "market_index" in out.columns
        if has_mi and split_daily_from_self:
            self_daily = out.groupby("date_str")["market_index"].mean().dropna()
            for k, v in self_daily.items():
                if k not in date_map:
                    date_map[k] = float(v)

        fallback_curve = self.mi_trend_model.predict(
            self._mi_curve_features(out["doy"].to_numpy(dtype=float))
        )
        mi_daily = out["date_str"].map(date_map).to_numpy(dtype=float)
        missing_daily = np.isnan(mi_daily)
        mi_daily = np.where(missing_daily, fallback_curve, mi_daily)
        out["mi_daily"] = mi_daily

        if has_mi:
            out["mi_isna"] = out["market_index"].isna().astype(float)
            mi_raw = out["market_index"].to_numpy(dtype=float)
            mi_filled = np.where(np.isnan(mi_raw), mi_daily, mi_raw)
        else:
            out["mi_isna"] = 0.0
            mi_filled = mi_daily

        out["mi_filled"] = mi_filled
        out["mi_within"] = mi_filled - mi_daily
        return out


def compute_huber_clean_mask(
    train_clean_cov: pd.DataFrame,
    threshold: float = 0.25,
) -> np.ndarray:
    """Identify corrupted posted_rate outliers (~1.4%) via quote_signal-free Huber fit.

    Returns a boolean mask where True indicates clean, uncorrupted rate observations.
    """
    log_rpm = np.log(train_clean_cov["posted_rate"].to_numpy(dtype=float) / train_clean_cov["distance"].to_numpy(dtype=float))
    X_huber = np.column_stack(
        [
            np.log(train_clean_cov["distance"].to_numpy(dtype=float)),
            1.0 / train_clean_cov["distance"].to_numpy(dtype=float),
            train_clean_cov["distance"].to_numpy(dtype=float) / 1000.0,
            (train_clean_cov["equipment"] == "Flatbed").to_numpy(dtype=float),
            (train_clean_cov["equipment"] == "Reefer").to_numpy(dtype=float),
            train_clean_cov["weight_clean"].to_numpy(dtype=float) / 10000.0,
            train_clean_cov["mi_filled"].to_numpy(dtype=float),
            train_clean_cov["doy"].to_numpy(dtype=float) / 365.0,
            train_clean_cov["pickup_lat"].to_numpy(dtype=float),
            train_clean_cov["pickup_lon"].to_numpy(dtype=float),
            train_clean_cov["delivery_lat"].to_numpy(dtype=float),
            train_clean_cov["delivery_lon"].to_numpy(dtype=float),
            np.exp(-train_clean_cov["days_to_qend"].to_numpy(dtype=float) / 15.0),
        ]
    )
    huber = HuberRegressor(max_iter=2000).fit(X_huber, log_rpm)
    residual = np.abs(log_rpm - huber.predict(X_huber))
    return residual < threshold


def prepare_target_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach rate-per-mile and log_rpm targets when posted_rate is available."""
    out = df.copy()
    if "posted_rate" in out.columns:
        out["rpm"] = out["posted_rate"].to_numpy(dtype=float) / out["distance"].to_numpy(dtype=float)
        out["log_rpm"] = np.log(out["rpm"])
    return out
