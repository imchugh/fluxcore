#!/usr/bin/env python3
"""Apply a site's resolved L3 config to an L2 xr.Dataset (PyFluxPro's L3).

The one place that knows about xr.Dataset in the L3 path, as L2_pipeline is
for L2. Calculations run in a fixed sequence (PyFluxPro's l3qc order); merges
run on demand, the first time anything asks for their target, so a site's
merge can use a calculated series (Ta merging Ta_SONIC_Av) without stating
any order:

1. Ta_SONIC_Av from Tv_SONIC_Av, using the merged AH (pulls the AH merge);
   then CO2_IRGA_Av, the CO2 dry mole fraction from CO2c_IRGA_Av, ps and the
   merged AH, with Ta from the site's co2 Ta sources, first available wins (a
   mole fraction the logger logged itself comes first; L1's moist-air one,
   which carries calculated_from in its instrument history, is replaced);
2. fluxes from the L2 covariances (pulls the Ta and AH merges): 2D rotation,
   Massman, Fh from Fhv, Fe, Fco2, WPL (open-path IRGAs only), per IRGA period;
3. each final flux merged from the calculated and the ingested series in the
   site's flux_preference order (an ingested flux in drop_ingested is never
   used);
4. Fg, Ts and Sws from the soil arrays, each plate corrected for heat storage
   with its own depth and sensors;
5. Fa, ET and L from the final series;
6. every remaining configured series.

Each value L3 calculates (steps 1, 2, the corrected Fg in 4, and 5) is
range-checked as it is made, so nothing downstream uses a rejected one; a
merged or averaged series passes through as L2 left it.

Each output overwrites any same-named L2 variable and gets a {var}_QCFlag.
Flag codes are domain.flags' L3_FLAGS: PyFluxPro's where one exists
(1 missing, 16 L3 range check), 25 and 26 fluxcore's own. The intermediates
(rotated and corrected covariances, densities) are not written.
"""

import json
import logging

import numpy as np
import xarray as xr

from fluxcore.domain.constants import CO2_MOL_MASS
from fluxcore.domain.flags import FLAG_CODES, L3_FLAGS, flag_attrs
from fluxcore.orchestration.L2_pipeline import QC_ATTRS
from fluxcore.services.data import calculations as calc
from fluxcore.services.metadata.canonical_quantity_registry import (
    build_canonical_quantity_registry,
)
from fluxcore.services.metadata.L3_config_schema import (
    FLUX_QUANTITIES,
    FluxPreference,
    IrgaPeriod,
    SiteL3Config,
)

logger = logging.getLogger(__name__)

_FLAG_ATTRS = flag_attrs(L3_FLAGS)

# L2 inputs of the flux calculation, by role.
_MEANS = {"Ux": "Ux_SONIC_Av", "Uy": "Uy_SONIC_Av", "Uz": "Uz_SONIC_Av"}
_SDS = {"UxUx": "Ux_SONIC_Sd", "UyUy": "Uy_SONIC_Sd", "UzUz": "Uz_SONIC_Sd"}
_COVARIANCES = (
    "UxUy", "UxUz", "UyUz",
    "UxT", "UyT", "UzT",
    "UxA", "UyA", "UzA",
    "UxC", "UyC", "UzC",
)  # fmt: skip


class _Output:
    """One L3 output: values, flag codes and attrs (1-D over time)."""

    def __init__(self, values, flags, attrs):
        self.values = np.asarray(values, dtype=float)
        self.flags = np.asarray(flags, dtype=int)
        self.attrs = dict(attrs)


class _L3Builder:
    def __init__(self, ds: xr.Dataset, config: SiteL3Config, defaults: dict):
        self.ds = ds
        self.config = config
        self.defaults = defaults
        self.n = ds.sizes["time"]
        self.out: dict[str, _Output] = {}
        self._building: set[str] = set()
        self._checked_names: set[str] = set()
        self._calculated = {
            "Ta_SONIC_Av": self._ta_sonic,
            "CO2_IRGA_Av": self._co2_irga,
        }
        self._registry = build_canonical_quantity_registry()

    # -- access -------------------------------------------------------------

    def l2(self, name: str) -> np.ndarray | None:
        """An L2 variable as a 1-D float array, or None if absent."""
        if name not in self.ds:
            return None
        return np.asarray(self.ds[name].values, dtype=float).reshape(self.n)

    def get(self, name: str) -> np.ndarray | None:
        """A series by name: built on first use, else calculated, else from L2.

        A merge's source named after its own target refers to the L2
        variable of that name (the merge is building the target).
        """
        if name in self.out:
            return self.out[name].values
        if name in self._building:
            return self.l2(name)
        if name in self.config.series:
            self._merge(name)  # writes nothing if no source is available
            return self.out[name].values if name in self.out else None
        if name in self._calculated:
            self._calculated[name]()
            return self.out[name].values if name in self.out else None
        return self.l2(name)

    def attrs_of(self, name: str) -> dict:
        if name in self.out:
            return self.out[name].attrs
        return dict(self.ds[name].attrs) if name in self.ds else {}

    def base_attrs(self, quantity: str) -> dict:
        if not self._registry.has_quantity(quantity):
            return {}
        meta = self._registry.get_base_metadata(quantity)
        attrs = {"long_name": meta.long_name, "units": meta.standard_units}
        if meta.standard_name:
            attrs["standard_name"] = meta.standard_name
        return attrs

    # -- merges ---------------------------------------------------------------

    def _merge(self, target: str) -> None:
        spec = self.config.series[target]
        self._building.add(target)
        try:
            sources = [(s, self.get(s)) for s in spec.sources]
        finally:
            self._building.discard(target)
        available = [(s, v) for s, v in sources if v is not None]
        missing = [s for s, v in sources if v is None]
        if missing:
            logger.warning(f"{target}: sources unavailable, skipped: {missing}")
        if not available:
            logger.warning(f"{target}: no source available, not written")
            return
        stack = np.vstack([v for _, v in available])
        if spec.method == "merge":
            values, flags = _first_available(stack)
        else:
            values, flags = _average(stack)
        attrs = _combined_attrs(
            [self.attrs_of(s) for s, _ in available], [s for s, _ in available]
        )
        attrs[f"l3_{spec.method}"] = ", ".join(s for s, _ in available)
        self.out[target] = _Output(values, flags, attrs)

    # -- 1: Ta from the sonic -------------------------------------------------

    def _ta_sonic(self) -> None:
        Tv, ps, AH = self.l2("Tv_SONIC_Av"), self.get("ps"), self.get("AH")
        if Tv is None or ps is None or AH is None:
            return
        # PyFluxPro's TaFromTv: SH with Tv standing in for the unknown Ta.
        SH = calc.calculate_SH_from_AH(AH=AH, Ta=Tv, ps=ps)
        values = calc.calculate_Ta_from_Tv(Tv=Tv, SH=SH)
        attrs = {
            **self.attrs_of("Tv_SONIC_Av"),
            **self.base_attrs("Ta"),
            "l3_calculation": "Ta from Tv_SONIC_Av and AH (PyFluxPro's TaFromTv)",
        }
        values, flags = self._checked("Ta_SONIC_Av", values, _missing_flags(values))
        self.out["Ta_SONIC_Av"] = _Output(values, flags, attrs)

    def _co2_irga(self) -> None:
        logged = self.l2("CO2_IRGA_Av")
        if logged is not None and _is_calculated(self.ds["CO2_IRGA_Av"]):
            logged = None  # L1's moist-air mole fraction: replaced here
        CO2c, ps, AH = self.l2("CO2c_IRGA_Av"), self.get("ps"), self.get("AH")
        ta_names = self._co2_ta_order()
        Ta_sources = [(n, self.get(n)) for n in ta_names]
        Ta_sources = [(n, v) for n, v in Ta_sources if v is not None]
        if CO2c is None or ps is None or AH is None or not Ta_sources:
            if logged is None:
                logger.warning("CO2_IRGA_Av not calculated: no CO2c, ps, AH or Ta")
                return
            values, flags, how = logged, _missing_flags(logged), "logged"
        else:
            Ta, ta_flags = _first_available(np.vstack([v for _, v in Ta_sources]))
            VP = calc.calculate_VP_from_AH(AH=AH, Ta=Ta)
            dry = calc.calculate_CO2_dry_mole_fraction(CO2c=CO2c, Ta=Ta, ps=ps, VP=VP)
            dry = np.where(np.isfinite(dry), dry, np.nan)
            dry_flags = np.where(np.isnan(dry), FLAG_CODES["missing"], ta_flags)
            dry, dry_flags = self._checked("CO2_IRGA_Av", dry, dry_flags)
            how = (
                "dry mole fraction from CO2c_IRGA_Av, ps, AH and Ta ("
                + ", then ".join(n for n, _ in Ta_sources)
                + ")"
            )
            if logged is None:
                values, flags = dry, dry_flags
            else:
                values, flags = _first_available(np.vstack([logged, dry]))
                flags = _keep_rejected(values, flags, dry_flags)
                how = f"logged, then {how}"
        attrs = {
            **self.attrs_of("CO2c_IRGA_Av" if CO2c is not None else "CO2_IRGA_Av"),
            **self.base_attrs("CO2"),
            "l3_calculation": how,
        }
        self.out["CO2_IRGA_Av"] = _Output(values, flags, attrs)

    def _co2_ta_order(self) -> list[str]:
        """Ta for the CO2 mole fraction: the site's co2 Ta sources, in order."""
        return list(self.config.co2_ta)

    def heights(self) -> dict[str, float | None]:
        return {
            v: self.ds[v].attrs.get("height")
            for v in self.ds.data_vars
            if not v.endswith("_QCFlag") and v != "crs"
        }

    # -- 2: fluxes from covariances ---------------------------------------------

    def calculated_fluxes(self) -> dict[str, np.ndarray]:
        """Fco2 (umol/m^2/s), Fe, Fh, Fm and ustar from the L2 covariances."""
        inputs = {k: self.l2(v) for k, v in {**_MEANS, **_SDS}.items()}
        inputs.update({c: self.l2(c) for c in _COVARIANCES})
        Ta, AH, ps = self.get("Ta"), self.get("AH"), self.get("ps")
        Tv, CO2c = self.l2("Tv_SONIC_Av"), self.l2("CO2c_IRGA_Av")
        if any(v is None for v in (Ta, AH, ps, Tv, CO2c)):
            logger.warning("fluxes not calculated: no Ta, AH, ps, Tv or CO2c")
            return {}
        for k in _SDS:
            inputs[k] = inputs[k] ** 2
        rot = calc.rotate_2d(**inputs)

        RH = calc.calculate_RH_from_AH(AH=AH, Ta=Ta)
        VP = calc.calculate_VP_from_AH(AH=AH, Ta=Ta)
        Rhoa = calc.calculate_moist_air_density(Ta=Ta, ps=ps, VP=VP)
        RhoCp = calc.calculate_rho_cp(Ta=Ta, Tv=Tv, ps=ps, AH=AH, RH=RH)
        SH = calc.calculate_SH_from_AH(AH=AH, Ta=Ta, ps=ps)

        cov = {k: np.full(self.n, np.nan) for k in ("uw", "vw", "wT", "wA", "wC")}
        wpl = np.zeros(self.n, dtype=bool)
        sonic_geometry = self.defaults["instrument_geometry"]["sonic"]
        irga_geometry = self.defaults["instrument_geometry"]["irga"]
        for sonic, irga, mask in self._geometry_groups():
            s, g = sonic_geometry[sonic], irga_geometry[irga.instrument]
            corrected = calc.massman_correction(
                *(rot[k][mask] for k in ("uw", "vw", "wT", "wA", "wC", "u")),
                Ta[mask],
                ps[mask],
                AH[mask],
                zmd=self.config.zmd,
                lateral_separation=irga.lateral_separation,
                longitudinal_separation=irga.longitudinal_separation,
                sonic_path_vertical=s["path_vertical"],
                sonic_path_horizontal=s["path_horizontal"],
                sonic_path_tv=s["path_tv"],
                irga_path_diameter=g["path_diameter"],
                irga_path_length=g["path_length"],
                averaging_period=60.0 * int(self.ds.attrs["time_step"]),
            )
            for k in cov:
                cov[k][mask] = corrected[k]
            wpl[mask] = irga.apply_wpl

        ustar = calc.calculate_ustar(cov["uw"], cov["vw"])
        Fm = calc.calculate_Fm(cov["uw"], cov["vw"], Rhoa)
        Fhv = calc.calculate_Fhv(cov["wT"], RhoCp)
        Fh = calc.calculate_Fh_from_Fhv(
            Fhv=Fhv, Tv=Tv, SH=SH, wT=cov["wT"], wA=cov["wA"], RhoCp=RhoCp, Rhoa=Rhoa
        )
        Fe = calc.calculate_Fe(cov["wA"], Ta)
        Fco2 = cov["wC"]  # mg/m^2/s
        Fe_wpl = calc.wpl_correct_Fe(Fe=Fe, Fh=Fh, Ta=Ta, ps=ps, AH=AH, RhoCp=RhoCp)
        Fco2_wpl = calc.wpl_correct_Fco2(
            Fco2=Fco2, Fe=Fe_wpl, Fh=Fh, CO2c=CO2c, Ta=Ta, ps=ps, AH=AH, RhoCp=RhoCp
        )
        Fe = np.where(wpl, Fe_wpl, Fe)
        Fco2 = np.where(wpl, Fco2_wpl, Fco2) * 1000 / CO2_MOL_MASS
        out = {"Fco2": Fco2, "Fe": Fe, "Fh": Fh, "Fm": Fm, "ustar": ustar}
        return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}

    def _geometry_groups(self):
        """(sonic instrument, IRGA period, record mask) for each geometry in use."""
        times = self.ds["time"].values
        sonic_periods = _history_periods(self.ds, "Ux_SONIC_Av", roles=(None,))
        known = self.defaults["instrument_geometry"]["sonic"]
        unknown = sorted({p["instrument"] for p in sonic_periods} - set(known))
        if unknown:
            raise ValueError(
                f"{self.config.site_name}: no L3 instrument geometry for sonic(s) "
                f"{unknown}; add them to _L3_defaults.yml instrument_geometry"
            )
        for irga in self.config.irga_periods:
            in_irga = _period_mask(times, irga.start, irga.end)
            for sp in sonic_periods:
                mask = in_irga & _period_mask(times, sp.get("start"), sp.get("end"))
                if mask.any():
                    yield sp["instrument"], irga, mask

    # -- 3: final fluxes ------------------------------------------------------

    def merge_fluxes(self) -> None:
        calculated = self.calculated_fluxes() if self.config.calculate_fluxes else {}
        calc_flags = {}
        for q, v in calculated.items():
            calculated[q], calc_flags[q] = self._checked(q, v, _missing_flags(v))
        for q in FLUX_QUANTITIES:
            ingested = None if q in self.config.drop_ingested else self.l2(q)
            candidates = {"calculated": calculated.get(q), "ingested": ingested}
            order = (
                ["calculated", "ingested"]
                if self.config.flux_preference == FluxPreference.CALCULATED
                else ["ingested", "calculated"]
            )
            used = [k for k in order if candidates[k] is not None]
            if not used:
                continue
            values, flags = _first_available(np.vstack([candidates[k] for k in used]))
            if q in calc_flags:
                flags = _keep_rejected(values, flags, calc_flags[q])
            like = q if ingested is not None else "UzC"
            attrs = {**self.attrs_of(like), **self.base_attrs(q)}
            attrs["l3_merge"] = ", ".join(used)
            self.out[q] = _Output(values, flags, attrs)

    # -- 4: soil ---------------------------------------------------------------

    def soil(self) -> None:
        arrays = self.config.soil_arrays
        if not arrays:
            return
        correct = self.config.correct_fg_for_storage
        soil = self.config.soil
        interval = 60.0 * int(self.ds.attrs["time_step"])
        fg_cols, ts_cols, sws_cols = [], [], []
        dropped = np.zeros(self.n, dtype=bool)
        fallback = {q: np.zeros(self.n, dtype=bool) for q in ("Fg", "Ts", "Sws")}
        for array in arrays.values():
            plate = self.l2(array.Fg)
            Ts, ts_flag = _first_available(np.vstack([self.l2(n) for n in array.Ts]))
            Sws, sws_flag = _first_available(np.vstack([self.l2(n) for n in array.Sws]))
            ts_cols.append(Ts)
            sws_cols.append(Sws)
            fallback["Ts"] |= ts_flag == FLAG_CODES["fallback"]
            fallback["Sws"] |= sws_flag == FLAG_CODES["fallback"]
            if not correct:
                fg_cols.append(plate)
                continue
            # Storage per Ts candidate, from that sensor's own record, then the
            # first available: a switch of sensor never makes a dTs/dt spike.
            depth = abs(float(self.ds[array.Fg].attrs["height"]))
            per_sensor = np.vstack(
                [
                    calc.calculate_soil_heat_storage(
                        Ts=self.l2(n),
                        Sws=Sws,
                        depth=depth,
                        bulk_density=soil.bulk_density,
                        organic_content=soil.organic_content,
                        interval_seconds=interval,
                    )
                    for n in array.Ts
                ]
            )
            storage, storage_flag = _first_available(per_sensor)
            corrected = plate + storage
            fg_cols.append(corrected)
            dropped |= np.isfinite(plate) & ~np.isfinite(storage)
            used = np.isfinite(corrected)
            fallback["Fg"] |= used & (
                (storage_flag == FLAG_CODES["fallback"])
                | (sws_flag == FLAG_CODES["fallback"])
            )

        names = {"Fg": [a.Fg for a in arrays.values()]}
        names["Ts"] = sorted({n for a in arrays.values() for n in a.Ts})
        names["Sws"] = sorted({n for a in arrays.values() for n in a.Sws})
        for q, cols in (("Fg", fg_cols), ("Ts", ts_cols), ("Sws", sws_cols)):
            values, flags = _average(np.vstack(cols))
            flags = np.where((flags == 0) & fallback[q], FLAG_CODES["fallback"], flags)
            if q == "Fg":
                flags = np.where(dropped, FLAG_CODES["soil_array_dropped"], flags)
                if correct:
                    values, flags = self._checked("Fg", values, flags)
            attrs = _combined_attrs([self.attrs_of(n) for n in names[q]], names[q])
            attrs.update(self.base_attrs(q))
            attrs["l3_soil_arrays"] = json.dumps(
                {k: a.model_dump(exclude_none=True) for k, a in arrays.items()}
            )
            if q == "Fg":
                attrs["l3_storage_corrected"] = str(correct).lower()
            self.out[q] = _Output(values, flags, attrs)

    # -- 5: dependents --------------------------------------------------------

    def dependents(self) -> None:
        Ta, ps, AH = self.get("Ta"), self.get("ps"), self.get("AH")
        Fn, Fg = self.get("Fn"), self.get("Fg")
        Fe, Fh, ustar = (self.get(q) for q in ("Fe", "Fh", "ustar"))
        interval = 60.0 * int(self.ds.attrs["time_step"])
        if Fn is not None and Fg is not None:
            self._derived("Fa", calc.calculate_available_energy(Fn=Fn, Fg=Fg), "Fn")
        if Fe is not None and Ta is not None:
            self._derived(
                "ET", calc.calculate_ET(Fe=Fe, Ta=Ta, interval_seconds=interval), "Fe"
            )
        if all(v is not None for v in (Ta, ps, AH, ustar, Fh)):
            L = calc.calculate_monin_obukhov_length(
                Ta=Ta, ps=ps, AH=AH, ustar=ustar, Fh=Fh
            )
            self._derived("L", L, "Fh")

    def _derived(self, name: str, values, like: str) -> None:
        values = np.where(np.isfinite(values), values, np.nan)
        attrs = {
            k: v
            for k, v in self.attrs_of(like).items()
            if k not in ("long_name", "standard_name", "units", "l3_merge")
        }
        attrs.update(self.base_attrs(name))
        values, flags = self._checked(name, values, _missing_flags(values))
        self.out[name] = _Output(values, flags, attrs)

    # -- run --------------------------------------------------------------------

    def run(self) -> dict[str, _Output]:
        # Divisions by a zero flux or wind speed give inf, set to NaN on output.
        with np.errstate(divide="ignore", invalid="ignore"):
            self.get("Ta_SONIC_Av")
            self.get("CO2_IRGA_Av")
            self.merge_fluxes()
            self.soil()
            self.dependents()
            for target in self.config.series:
                self.get(target)
        for name in self._checked_names:
            if name in self.out:
                lower, upper, source = self.config.range_check[name]
                self.out[name].attrs["l3_range_check"] = f"{lower},{upper} ({source})"
        return self.out

    def _checked(self, name: str, values, flags):
        """Range-check values L3 calculated: rejected ones NaN, flagged 16."""
        if name not in self.config.range_check:
            return values, flags
        self._checked_names.add(name)
        lower, upper, _ = self.config.range_check[name]
        bad = (values < lower) | (values > upper)
        return np.where(bad, np.nan, values), np.where(
            bad, FLAG_CODES["L3_range_check"], flags
        )


def apply_l3(ds: xr.Dataset, config: SiteL3Config, defaults: dict) -> xr.Dataset:
    """Run L3 over an L2 Dataset; return it with the L3 outputs added.

    config is the site's resolved L3 config (L3_config_schema.
    resolve_L3_config_from_dataset) and defaults the shared L3 defaults it
    was resolved with (for the instrument geometry).
    """
    outputs = _L3Builder(ds, config, defaults).run()
    ds = ds.copy()
    dims = ("time", "latitude", "longitude")
    shape = (-1, 1, 1) if all(d in ds.dims for d in dims) else (-1,)
    dims = dims if len(shape) == 3 else ("time",)
    for name, o in outputs.items():
        for stale in (name, f"{name}_QCFlag"):
            if stale in ds:
                ds = ds.drop_vars(stale)
        ds[name] = (dims, o.values.reshape(shape))
        ds[name].attrs = {k: v for k, v in o.attrs.items() if k not in QC_ATTRS}
        ds[f"{name}_QCFlag"] = (dims, o.flags.reshape(shape))
        ds[f"{name}_QCFlag"].attrs = {
            "long_name": f"{name} QC flag",
            "units": "1",
            **_FLAG_ATTRS,
        }
    ds.attrs.update(_provenance_attrs(config))
    return ds


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _first_available(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per record, the first finite row; flags 0 (first row), fallback, missing."""
    finite = np.isfinite(stack)
    idx = np.argmax(finite, axis=0)
    any_ = finite.any(axis=0)
    values = np.where(any_, stack[idx, np.arange(stack.shape[1])], np.nan)
    flags = np.where(idx == 0, 0, FLAG_CODES["fallback"])
    return values, np.where(any_, flags, FLAG_CODES["missing"])


def _average(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per record, the mean of the finite rows; flags 0 or missing."""
    finite = np.isfinite(stack)
    count = finite.sum(axis=0)
    total = np.where(finite, stack, 0.0).sum(axis=0)
    values = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return values, np.where(count > 0, 0, FLAG_CODES["missing"])


def _is_calculated(var: xr.DataArray) -> bool:
    """Whether any period of the variable's instrument history was calculated."""
    return any(
        period.get("calculated_from")
        for role in var.attrs.get("instrument_history") or []
        for period in role.get("periods", [])
    )


def _keep_rejected(values, flags, candidate_flags) -> np.ndarray:
    """Where a merge found nothing, keep a range-check rejection's code."""
    rejected = candidate_flags == FLAG_CODES["L3_range_check"]
    return np.where(np.isnan(values) & rejected, FLAG_CODES["L3_range_check"], flags)


def _missing_flags(values) -> np.ndarray:
    return np.where(np.isfinite(values), 0, FLAG_CODES["missing"])


def _combined_attrs(attr_list: list[dict], names: list[str]) -> dict:
    """The first source's attrs; instrument facts kept only if all sources agree."""
    attrs = dict(attr_list[0])
    for key in ("instrument", "instrument_uri", "instrument_history", "height"):
        values = {
            json.dumps(a.get(key), sort_keys=True, default=str) for a in attr_list
        }
        if len(values) > 1:
            attrs.pop(key, None)
    return attrs


def _history_periods(ds: xr.Dataset, name: str, roles) -> list[dict]:
    """The periods of name's instrument history for the first matching role."""
    if name in ds:
        for role in ds[name].attrs.get("instrument_history") or []:
            if role.get("role") in roles:
                return list(role.get("periods", []))
    return [
        {"instrument": ds[name].attrs.get("instrument"), "start": None, "end": None}
    ]


def _period_mask(times: np.ndarray, start, end) -> np.ndarray:
    """Records within an inclusive, possibly open-ended period."""
    mask = np.ones(len(times), dtype=bool)
    if start is not None:
        mask &= times >= np.datetime64(start)
    if end is not None:
        mask &= times <= np.datetime64(end)
    return mask


def _provenance_attrs(config: SiteL3Config) -> dict:
    """Global attrs recording the facts and choices L3 ran with."""

    def period(p: IrgaPeriod) -> dict:
        return {
            "instrument": p.instrument,
            "start": p.start,
            "end": p.end,
            "apply_wpl": p.apply_wpl,
            "lateral_separation": p.lateral_separation,
            "vertical_separation": p.vertical_separation,
            "separation_source": str(p.separation_source),
        }

    attrs = {
        "l3_flux_preference": str(config.flux_preference),
        "l3_drop_ingested": ", ".join(config.drop_ingested) or "none",
        "l3_calculate_fluxes": str(config.calculate_fluxes).lower(),
        "l3_irga_periods": json.dumps([period(p) for p in config.irga_periods]),
        "l3_soil_bulk_density": config.soil.bulk_density,
        "l3_soil_organic_content": config.soil.organic_content,
        "l3_soil_source": str(config.soil.source),
        "l3_defaulted": "; ".join(config.defaulted) or "none",
    }
    if config.zmd is not None:
        attrs["l3_zmd"] = config.zmd
        attrs["l3_zmd_source"] = str(config.zmd_source)
        attrs["l3_zmd_height_from"] = config.zmd_height_from
    return attrs
