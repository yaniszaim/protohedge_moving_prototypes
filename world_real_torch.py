"""Contract-consistent real-data world for PyTorch ProtoHedge."""

from pathlib import Path

import numpy as np

from deephedging.base_torch import Config, DIM_DUMMY, assert_iter_not_is_nan, pdct
from deephedging.panel_data_pipeline import EPISODE_SCHEMA, load_episode_dataset


class _ConfigAdapter(dict):
    def __call__(self, key, default=None, *args, **kwargs):
        return self.get(key, default)

    def copy(self):
        return _ConfigAdapter(self)

    def input_dict(self):
        return dict(self)

    def usage_report(self):
        return {}

    def input_report(self):
        return {}

    def done(self):
        return None


def _as_config(config):
    return _ConfigAdapter(config) if isinstance(config, dict) else config


def _resolve_data_path(path):
    path = Path(path).expanduser()
    root = Path(__file__).resolve().parent
    candidates = [path] if path.is_absolute() else [path, root / path, root / "Data" / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not find corrected real-data file '{path}'")


class RealWorld_Spot_ATM_Torch:
    """A self-financing spot hedge for a fixed call liability.

    Input files must follow ``protohedge.contract_episode.v3``.  For each of T
    decisions the position held over the next interval earns the CRSP
    total-return gain ``delta_t * S_t * RET_{t+1}``, including distributions.
    The claim balance includes the option
    premium by default, so a zero terminal gain has an economic interpretation.
    """

    def __init__(self, config: Config, dtype=np.float32):
        config = _as_config(config)
        self.np_dtype = np.dtype(dtype)
        self.config = config.copy()
        data_path = _resolve_data_path(
            config("data_path", "Data/CORRECTED_PANEL/episodes/SPY_contract_episodes_v3.npz")
        )
        cost_s = float(config("cost_s", 0.0002))
        lbnd_as = float(config("lbnd_as", -5.0))
        ubnd_as = float(config("ubnd_as", 5.0))
        dt = float(config("dt", 1.0 / 252.0))
        normalize = bool(config("normalize", True))
        include_premium = bool(config("include_premium", True))
        require_total_return = bool(config("require_total_return", True))
        position_bounds = bool(config("position_bounds", False))
        lbnd_delta_s = float(config("lbnd_delta_s", -2.0))
        ubnd_delta_s = float(config("ubnd_delta_s", 2.0))
        sample_indices = config("sample_indices", None)
        samples = config("samples", None)
        sample_start = int(config("sample_start", 0))
        shuffle = bool(config("shuffle", False))
        seed = int(config("seed", 1234))
        if hasattr(config, "done"):
            config.done()

        dataset = load_episode_dataset(data_path)
        hedge_return_source = str(np.asarray(dataset["hedge_return_source"]).item())
        if require_total_return and hedge_return_source != "crsp_total_return":
            raise ValueError(
                "The empirical paper world requires CRSP RET/DlyRet hedge gains; "
                f"dataset source is {hedge_return_source!r}"
            )
        n_total = len(dataset["spot"])
        if sample_indices is not None:
            indices = np.asarray(sample_indices, dtype=np.int64)
        elif samples is not None:
            samples = int(samples)
            if samples < 1 or samples > n_total:
                raise ValueError(f"samples must be in [1, {n_total}]")
            if shuffle:
                indices = np.sort(
                    np.random.default_rng(seed).choice(n_total, size=samples, replace=False)
                )
            else:
                indices = np.arange(sample_start, sample_start + samples, dtype=np.int64)
        else:
            indices = np.arange(n_total, dtype=np.int64)
        if len(indices) == 0 or indices.min() < 0 or indices.max() >= n_total:
            raise IndexError("sample_indices are empty or outside the episode dataset")

        def take(name, cast=True):
            values = np.asarray(dataset[name])[indices]
            return values.astype(self.np_dtype, copy=False) if cast else values

        spot_raw = take("spot")
        hedge_gain_raw = take("hedge_gain")
        option_price_raw = take("option_price")
        option_delta = take("option_delta")
        option_vega_raw = take("option_vega")
        option_spread_raw = take("option_spread")
        ivol = take("ivol")
        strike_raw = take("strike")
        premium_raw = take("premium")
        terminal_liability_raw = take("terminal_liability")
        scale = np.maximum(np.abs(spot_raw[:, :1]), np.asarray(1e-8, dtype=self.np_dtype))
        if normalize:
            spot = spot_raw / scale
            hedge_gain = hedge_gain_raw / scale
            option_price = option_price_raw / scale
            option_vega = option_vega_raw / scale
            option_spread = option_spread_raw / scale
            strike = strike_raw / scale[:, 0]
            premium = premium_raw / scale[:, 0]
            terminal_liability = terminal_liability_raw / scale[:, 0]
        else:
            spot = spot_raw
            hedge_gain = hedge_gain_raw
            option_price = option_price_raw
            option_vega = option_vega_raw
            option_spread = option_spread_raw
            strike = strike_raw
            premium = premium_raw
            terminal_liability = terminal_liability_raw
            scale = np.ones_like(scale)

        self.data_path = data_path
        self.dataset_schema = str(np.asarray(dataset["schema_version"]).item())
        if self.dataset_schema != EPISODE_SCHEMA:
            raise ValueError(f"Unexpected real-data schema {self.dataset_schema}")
        self.ticker = str(np.asarray(dataset["ticker"]).item())
        self.episode_indices = indices
        self.episode_dates = take("dates", cast=False)
        self.contract_ids = take("contract_id", cast=False).astype(str)
        self.expiry_dates = take("expiry_date", cast=False)
        self.nSamples = len(indices)
        self.nSteps = int(spot.shape[1] - 1)
        self.nInst = 1
        self.dt = dt
        self.normalize = normalize
        self.include_premium = include_premium
        self.hedge_return_source = hedge_return_source
        self.position_bounds = position_bounds
        self.timeline = np.linspace(0.0, self.nSteps * dt, self.nSteps + 1, dtype=np.float32)
        self.unique_id = f"{EPISODE_SCHEMA}:{self.ticker}:{data_path}"

        if option_price.shape[1] != self.nSteps:
            raise ValueError("Option state rows must match the number of decisions")
        price = spot[:, :-1]
        cost = (cost_s * np.abs(price))[:, :, None]
        terminal_cost = (cost_s * np.abs(spot[:, -1]))[:, None]
        hedges = hedge_gain[:, :, None]
        ubnd_a = np.full_like(hedges, ubnd_as)
        lbnd_a = np.full_like(hedges, lbnd_as)
        payoff = -terminal_liability
        if include_premium:
            payoff = payoff + premium
        time_left = np.arange(self.nSteps, 0, -1, dtype=self.np_dtype) * dt
        time_left = np.broadcast_to(time_left[None, :], (self.nSamples, self.nSteps)).copy()

        self.data = pdct()
        self.data.market = pdct(
            hedges=hedges,
            cost=cost,
            terminal_cost=terminal_cost,
            ubnd_a=ubnd_a,
            lbnd_a=lbnd_a,
            payoff=payoff.astype(self.np_dtype),
            # One means gym PnL uses the post-trade held position on each return gain.
            self_financing=np.asarray(1.0, dtype=self.np_dtype),
        )
        if position_bounds:
            self.data.market.ubnd_delta = np.full_like(hedges, ubnd_delta_s)
            self.data.market.lbnd_delta = np.full_like(hedges, lbnd_delta_s)

        self.data.features = pdct(
            per_step=pdct(
                cost=cost,
                price=price,
                ubnd_a=ubnd_a,
                lbnd_a=lbnd_a,
                time_left=time_left,
                sqrt_time_left=np.sqrt(time_left),
                spot=price,
                liability_price=option_price,
                liability_delta=option_delta,
                liability_vega=option_vega,
                liability_spread=option_spread,
                ivol=ivol,
                # Compatibility aliases refer to the same fixed liability.
                call_price=option_price,
                call_delta=option_delta,
                call_vega=option_vega,
            ),
            per_path=pdct(
                premium=premium[:, None],
                strike=strike[:, None],
                terminal_liability=terminal_liability[:, None],
            ),
        )
        self.data.features.per_path[DIM_DUMMY] = np.zeros(
            (self.nSamples, 1), dtype=self.np_dtype
        )
        assert_iter_not_is_nan(self.data, "data")
        self.torch_data = dict(features=self.data.features, market=self.data.market)
        self.tf_data = self.torch_data
        self.details = pdct(
            spot_all=spot,
            spot_raw=spot_raw,
            hedge_gain=hedge_gain,
            total_return=hedge_gain / np.maximum(spot[:, :-1], 1e-8),
            call_price_raw=option_price_raw,
            liability_price=option_price,
            liability_delta=option_delta,
            premium=premium,
            terminal_liability=terminal_liability,
            strike=strike,
            ivol=ivol,
            dates=self.episode_dates,
        )
        assert_iter_not_is_nan(
            {key: value for key, value in self.details.items() if np.issubdtype(np.asarray(value).dtype, np.number)},
            "details",
        )
        self.sample_weights = np.full(
            self.nSamples, 1.0 / float(self.nSamples), dtype=self.np_dtype
        )
        self.torch_sample_weights = self.sample_weights[:, None]
        self.torch_y = np.zeros(self.nSamples, dtype=self.np_dtype)
        self.tf_sample_weights = self.torch_sample_weights
        self.tf_y = self.torch_y
        self.inst_names = ["spot"]

    def clone(self, config_overwrite=Config(), **kwargs):
        config = dict(self.config)
        if isinstance(config_overwrite, dict):
            config.update(config_overwrite)
        elif hasattr(config_overwrite, "input_dict"):
            config.update(config_overwrite.input_dict())
        config.update(kwargs)
        return RealWorld_Spot_ATM_Torch(config, dtype=self.np_dtype)

    def plot(self, *args, **kwargs):
        raise NotImplementedError("Use the experiment diagnostics for real-data plots")
