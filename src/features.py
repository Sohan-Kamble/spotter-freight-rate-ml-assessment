"""Feature engineering for semi-parametric extrapolation, spatial RBFs, and residual trees."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer


# Symmetric 7x8 spatial RBF grid over normalized US coordinates
_GRID_LAT, _GRID_LON = np.meshgrid(np.linspace(-2.0, 2.0, 7), np.linspace(-2.2, 2.0, 8))
SPATIAL_RBF_CENTERS = np.column_stack([_GRID_LAT.ravel(), _GRID_LON.ravel()])
SPATIAL_RBF_SIGMA = 1.0


def _geo_basis(lat: np.ndarray, lon: np.ndarray, poly_deg: int = 1) -> np.ndarray:
    """Compute bounded-degree coordinate polynomial plus smooth Gaussian RBF features."""
    la = (lat - 36.0) / 5.0
    lo = (lon + 92.0) / 15.0
    d2 = (la[:, None] - SPATIAL_RBF_CENTERS[None, :, 0]) ** 2 + (
        lo[:, None] - SPATIAL_RBF_CENTERS[None, :, 1]
    ) ** 2
    rbf = np.exp(-d2 / (2.0 * SPATIAL_RBF_SIGMA**2))
    if poly_deg <= 0:
        return rbf
    poly_cols = [la, lo]
    if poly_deg >= 2:
        poly_cols.extend([la**2, la * lo, lo**2])
    if poly_deg >= 3:
        poly_cols.extend([la**3, (la**2) * lo, la * (lo**2), lo**3])
    return np.hstack([np.column_stack(poly_cols), rbf])


@dataclass
class SemiParametricBasis:
    """Constructs extrapolating temporal/macro basis and static spatial/spline basis.

    Separating `X_core` (linearly/quadratically stabilized time trend, annual harmonic,
    bounded quarter-end splines, equipment shifts, DOW, EIV market_index, and
    market_index * log_distance elasticity) from `X_static` (nonlinear distance/weight
    splines and symmetric 2D spatial potential) prevents tree models from clamping at
    temporal boundaries and avoids cubic spatial extrapolation on edge cities.
    """

    spline_dist: SplineTransformer
    spline_weight: SplineTransformer
    spline_qend: SplineTransformer
    poly_deg: int = 1
    alpha_static: float = 0.75
    alpha_geo: float = 0.50
    pen_t2: float = 10.0

    @classmethod
    def fit(
        cls,
        clean_train_df: pd.DataFrame,
        poly_deg: int = 1,
        alpha_static: float = 0.75,
        alpha_geo: float = 0.50,
        pen_t2: float = 10.0,
    ) -> "SemiParametricBasis":
        """Fit spline knots strictly on the training split."""
        logd = np.log(clean_train_df["distance"].to_numpy(dtype=float))[:, None]
        w_scaled = (clean_train_df["weight_clean"].to_numpy(dtype=float) / 10_000.0)[:, None]
        dq_capped = np.minimum(clean_train_df["days_to_qend"].to_numpy(dtype=float), 45.0)[:, None]

        spline_dist = SplineTransformer(n_knots=16, degree=3, include_bias=False).fit(logd)
        spline_weight = SplineTransformer(n_knots=10, degree=3, include_bias=False).fit(w_scaled)
        spline_qend = SplineTransformer(n_knots=6, degree=3, include_bias=False).fit(dq_capped)
        return cls(
            spline_dist=spline_dist,
            spline_weight=spline_weight,
            spline_qend=spline_qend,
            poly_deg=poly_deg,
            alpha_static=alpha_static,
            alpha_geo=alpha_geo,
            pen_t2=pen_t2,
        )

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return `(X_core, X_static)` feature matrices pre-scaled for unit Ridge penalty."""
        dist = df["distance"].to_numpy(dtype=float)
        logd = np.log(dist)[:, None]
        invd = (1.0 / dist)[:, None]
        w_scaled = (df["weight_clean"].to_numpy(dtype=float) / 10_000.0)[:, None]
        w_isna = df["weight_isna"].to_numpy(dtype=float)[:, None]

        is_fb = (df["equipment"] == "Flatbed").to_numpy(dtype=float)[:, None]
        is_rf = (df["equipment"] == "Reefer").to_numpy(dtype=float)[:, None]

        t = (df["doy"].to_numpy(dtype=float) / 365.0)[:, None]
        th = 2.0 * np.pi * t
        t2_scaled = (t**2) / np.sqrt(self.pen_t2)
        dq_capped = np.minimum(df["days_to_qend"].to_numpy(dtype=float), 45.0)[:, None]
        q_basis = self.spline_qend.transform(dq_capped)

        mi_daily = df["mi_daily"].to_numpy(dtype=float)[:, None]
        mi_within = df["mi_within"].to_numpy(dtype=float)[:, None]
        mi_x_logd = (mi_daily - 1.08) * (logd - 6.8)

        dow_arr = df["dow"].to_numpy()
        dow_cols = [(dow_arr == i).astype(float)[:, None] for i in range(6)]

        # Scale low-dimensional extrapolating terms by 20x so Ridge imposes negligible shrinkage
        X_core = (
            np.hstack(
                [
                    is_fb,
                    is_rf,
                    mi_daily,
                    mi_within,
                    mi_x_logd,
                    t,
                    t2_scaled,
                    np.sin(th),
                    np.cos(th),
                    q_basis,
                    q_basis * is_fb,
                    q_basis * is_rf,
                    *dow_cols,
                ]
            )
            * 20.0
        )

        # Static spatial + spline terms: symmetric spatial potential (Gp + Gd)
        geo_p = _geo_basis(
            df["pickup_lat"].to_numpy(dtype=float),
            df["pickup_lon"].to_numpy(dtype=float),
            poly_deg=self.poly_deg,
        )
        geo_d = _geo_basis(
            df["delivery_lat"].to_numpy(dtype=float),
            df["delivery_lon"].to_numpy(dtype=float),
            poly_deg=self.poly_deg,
        )
        X_geo = (geo_p + geo_d) / np.sqrt(self.alpha_geo)

        Sd = self.spline_dist.transform(logd)
        Sw = self.spline_weight.transform(w_scaled)
        ld_centered = logd - 6.8
        w_centered = w_scaled - 3.14
        X_interact = np.hstack(
            [
                ld_centered * is_fb,
                ld_centered * is_rf,
                w_centered * is_fb,
                w_centered * is_rf,
            ]
        )
        X_splines = np.hstack([Sd, invd * 100.0, Sw, w_isna, X_interact]) / np.sqrt(self.alpha_static)
        X_static = np.hstack([X_splines, X_geo])
        return X_core, X_static


def make_static_tree_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build stationary physical and geographic features for GBDT and MLP residual learners.

    Intentionally excludes calendar day/month and `quote_signal` so residual learners
    never overfit to noisy quotes or clamp on out-of-range future dates.
    """
    plat = df["pickup_lat"].to_numpy(dtype=float)
    plon = df["pickup_lon"].to_numpy(dtype=float)
    dlat = df["delivery_lat"].to_numpy(dtype=float)
    dlon = df["delivery_lon"].to_numpy(dtype=float)

    earth_miles = 3958.8
    p1, p2 = np.radians(plat), np.radians(dlat)
    a = (
        np.sin(np.radians(dlat - plat) / 2.0) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.radians(dlon - plon) / 2.0) ** 2
    )
    haversine = 2.0 * earth_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    dist = df["distance"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "mid_lat": 0.5 * (plat + dlat),
            "mid_lon": 0.5 * (plon + dlon),
            "abs_dlat": np.abs(plat - dlat),
            "abs_dlon": np.abs(plon - dlon),
            "pickup_lat": plat,
            "pickup_lon": plon,
            "delivery_lat": dlat,
            "delivery_lon": dlon,
            "distance": dist,
            "log_distance": np.log(dist),
            "inv_distance": 1.0 / dist,
            "haversine": haversine,
            "circuity": dist / np.maximum(haversine, 1.0),
            "eq_flatbed": (df["equipment"] == "Flatbed").to_numpy(dtype=float),
            "eq_reefer": (df["equipment"] == "Reefer").to_numpy(dtype=float),
            "weight_clean": df["weight_clean"].to_numpy(dtype=float),
            "weight_isna": df["weight_isna"].to_numpy(dtype=float),
            "mi_within": df["mi_within"].to_numpy(dtype=float),
        },
        index=df.index,
    )
