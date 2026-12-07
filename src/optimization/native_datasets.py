"""Bind canonical CPU preparation to GPU datasets without copying candle histories.

Existing candle/BTC segments are borrowed; only compact timestamp windows are owned
here and reused by content. Close the service before closing this registry.
"""

import json
import logging
import math
import time
from itertools import product

import numpy as np

from optimization.gpu.datasets import PreparedGpuDataset
from optimization.native_planning import NativeCandidatePlanner, ScenarioBinding, execution_key
from optimization.fine_tune_anchors import ANCHOR_GENE_KEY
from optimization.gpu.model import gpu_side_enabled
from optimization.gpu.service import require_no_unclosed_short_trailing_tails
from optimization.native_results import CanonicalResultScorer
from config.project import project_config
from config.gpu import validate_gpu_backtest_config
from optimizer_overrides import unstuck_ema_spans_coupled
from optimization.prepared_dataset_identity import _array_identity
from shared_arrays import SharedArrayManager, attach_shared_array
from utils import date_to_ts
from warmup_utils import compute_backtest_warmup_minutes, compute_per_coin_warmup_minutes


def _worker_config(config):
    """Lower CPU-owned dependencies into ordinary backtest parameter inheritance."""
    from config.universe import fixed_runtime_universe_view
    result = project_config(fixed_runtime_universe_view(config), "backtest", record_step=False)
    for name in ("_coins_sources", "_raw", "_raw_effective", "_transform_log"):
        result.pop(name, None)
    if unstuck_ema_spans_coupled(config):
        kind = config['bot']["portfolio"]['strategy_kind']
        for patch in result.get("coin_overrides", {}).values():
            for side in ("long", "short"):
                side_patch = patch.get("bot", {}).get(side, {})
                strategy_patch = side_patch.get("strategy", {}).get(kind, {})
                if kind == "trailing_martingale":
                    strategy_patch = strategy_patch.get("entry", {})
                for name in ("ema_span_0_minutes", "ema_span_1_minutes"):
                    if name not in strategy_patch:
                        # No coin strategy pin: inherit the explicit request value.
                        side_patch.get("risk", {}).get("unstuck", {}).pop(name, None)
                        side_patch.pop(f"unstuck_{name.removesuffix('_minutes')}", None)
    return result


class NativeDatasetRegistry:
    def __init__(self, evaluator, *, standalone_candle_coins=None, metrics=None, overrides_list=None,
                 target_vendor: str | None = None):
        from optimize import config_to_individual, _canonicalize_optimizer_individual

        self._arrays = SharedArrayManager()
        self._timestamps = {}
        self._selections = {}
        self._closed = False
        self.scorer = CanonicalResultScorer(evaluator)
        base = self.scorer.base
        overrides = tuple(overrides_list if overrides_list is not None else
                          base.config["optimize"].get("enable_overrides", []))
        vector = config_to_individual(base.config, base.bounds, optimization_shape=base.optimization_shape)
        effective = _canonicalize_optimizer_individual(
            vector, base.config, base.bounds, base.sig_digits, base.key_paths, overrides,
        )
        if isinstance(metrics, str):
            raise ValueError("requested metrics must be a collection of names")
        requested = None if metrics is None else tuple(metrics)
        bindings = []
        try:
            if self.scorer.suite:
                for ctx in evaluator.contexts:
                    scenario = evaluator.build_scenario_candidate_config(effective, ctx)
                    for exchange in ctx.exchanges:
                        lazy = (ctx.master_hlcvs_specs or {}).get(exchange) is not None
                        candles = ctx.master_hlcvs_specs[exchange] if lazy else ctx.hlcvs_specs[exchange]
                        btc = ((ctx.master_btc_specs or {}).get(exchange) if lazy
                               else ctx.btc_usd_specs.get(exchange))
                        span = (ctx.time_slice or {}).get(exchange) if lazy else None
                        indices = ((ctx.coin_slice_indices or {}).get(exchange) if lazy
                                   else ctx.coin_indices.get(exchange))
                        columns = (ctx.candle_coins or {}).get(exchange)
                        if columns is None:
                            raise ValueError("prepared scenario must retain actual candle-column identities")
                        bindings.append(self._binding(
                            ctx.label, exchange, scenario, ctx.msss[exchange], candles, btc,
                            ctx.timestamps.get(exchange), columns, span, indices, requested, len(bindings),
                            (getattr(ctx, "selection_specs", None) or {}).get(exchange),
                        ))
            else:
                for exchange in base.exchanges:
                    columns = (standalone_candle_coins or {}).get(exchange)
                    if columns is None:
                        raise ValueError("standalone preparation must supply actual candle-column identities")
                    bindings.append(self._binding(
                        "base", exchange, effective, base.msss[exchange], base.hlcvs_specs[exchange],
                        base.btc_usd_specs.get(exchange), base.timestamps.get(exchange), columns,
                        None, None, requested, len(bindings), getattr(base, "selection_specs", {}).get(exchange),
                    ))
            self.bindings = self._execution_variants(
                base, evaluator, bindings, vector, overrides, target_vendor=target_vendor,
            )
            self.planner = NativeCandidatePlanner(evaluator, self.bindings, overrides_list=overrides)
            # Metric surface and effective static inputs must be valid before registration.
            started = time.perf_counter()
            plan = self.planner.prepare("preparation", vector)
            self.serial_preparation_seconds = time.perf_counter() - started
            self.requests_per_candidate = len(plan.requests)
        except BaseException:
            try:
                self.close()
            except BaseException:
                logging.exception("native dataset cleanup failed after preparation failure")
            raise

    @staticmethod
    def _execution_variants(base, evaluator, bindings, vector, overrides, *, target_vendor):
        from optimize import _canonicalize_optimizer_individual

        # Anchors and side enablement have finite choices. All other transported
        # numeric genes stay request-owned; arbitrary static changes still fail.
        dimensions = []
        for index, ((key, path), bound) in enumerate(zip(base.key_paths, base.bounds, strict=True)):
            if key == ANCHOR_GENE_KEY:
                dimensions.append((index, range(int(bound.low), int(bound.high) + 1)))
            elif (tuple(path[-2:]) in {("risk", "max_positions"), ("risk", "total_wallet_exposure_limit_ratio")}
                  and bound.low < bound.high):
                # Canonical endpoint preparation handles position rounding,
                # stepped bounds and fixed/mirrored policies. Raw zero crossing
                # is insufficient; equivalent endpoint contracts deduplicate below.
                dimensions.append((index, (bound.low, bound.high)))
        configurations = []
        for values in product(*(choices for _index, choices in dimensions)):
            candidate = list(vector)
            for (index, _choices), value in zip(dimensions, values, strict=True):
                candidate[index] = value
            effective = _canonicalize_optimizer_individual(
                candidate, base.config, base.bounds, base.sig_digits, base.key_paths, overrides,
            )
            configurations.append(effective)
        result = []
        contexts = {ctx.label: ctx for ctx in evaluator.contexts} if callable(
            getattr(evaluator, "build_scenario_candidate_config", None)) else {}
        for binding in bindings:
            variants = {}
            # Keep the original view's identity stable when it is usable.
            original = binding.dataset.policy_config()
            variants[execution_key(original)] = original
            for effective in configurations:
                if contexts:
                    effective = evaluator.build_scenario_candidate_config(effective, contexts[binding.scenario])
                variants.setdefault(execution_key(effective), effective)
            for index, effective in enumerate(variants.values()):
                # Reject unsupported reachable topologies before evolution,
                # rather than aborting a later cohort on a randomly drawn row.
                if not any(gpu_side_enabled(effective, side) for side in ("long", "short")):
                    raise ValueError(
                        f"GPU search space permits both sides disabled in scenario {binding.scenario!r}; "
                        "constrain at least one side to remain enabled or use a CPU backend"
                    )
                validate_gpu_backtest_config(effective, target_vendor=target_vendor)
                identity = binding.dataset_id if index == 0 else f"{binding.dataset_id}:variant:{index}"
                dataset = binding.dataset if index == 0 else binding.dataset.with_config(effective)
                NativeDatasetRegistry._validate_binding_trailing_tails(
                    binding.scenario, dataset
                )
                result.append(ScenarioBinding(binding.scenario, identity, dataset))
        return tuple(result)

    @staticmethod
    def _validate_binding_trailing_tails(scenario: str, dataset: PreparedGpuDataset) -> None:
        from backtest import (
            _get_backtest_coin_override,
            effective_backtest_approved_coins_by_side,
            normalize_backtest_coin,
        )
        from config.universe import approval_allows_coin, require_side_universe_sources

        config = dataset.execution_config()
        markets = json.loads(dataset.markets_json)
        coins = list(config["backtest"]["coins"][dataset.exchange])
        raw_candle_count = int(dataset.time_range[1] - dataset.time_range[0])
        candle_interval = int(config.get("backtest", {}).get("candle_interval_minutes", 1) or 1)
        meta = markets.get("__meta__", {}) if isinstance(markets, dict) else {}
        data_interval = int(meta.get("data_interval_minutes", candle_interval) or 1)
        offset_bars = int(meta.get("candle_interval_offset_bars", 0) or 0)

        ts_attachment = attach_shared_array(dataset.timestamps)
        try:
            timestamps = np.asarray(ts_attachment.array[slice(*dataset.timestamp_range)]).copy()
        finally:
            ts_attachment.close()

        if (
            "data_interval_minutes" not in meta
            and candle_interval > 1
            and len(timestamps) >= 2
            and (int(timestamps[1]) - int(timestamps[0])) == 60_000
        ):
            data_interval = 1

        if candle_interval > 1 and data_interval == 1:
            interval_ms = candle_interval * 60_000
            if len(timestamps) > 0 and (remainder := int(timestamps[0]) % interval_ms) != 0:
                offset_bars = int((interval_ms - remainder) // 60_000)
                timestamps = timestamps[offset_bars:]
            candle_count = max(0, (raw_candle_count - offset_bars) // candle_interval)
            timestamps = timestamps[::candle_interval][:candle_count]
            source_steps_1m = candle_count * candle_interval
        else:
            candle_count = raw_candle_count
            source_steps_1m = candle_count * (candle_interval if candle_interval > 1 else 1)

        candidate_start = meta.get(
            "effective_requested_start_ts",
            meta.get("requested_start_ts", config["backtest"].get("start_date")),
        )
        requested_start_idx = 0
        if candidate_start is not None and len(timestamps) > 0:
            req_ts = int(date_to_ts(candidate_start)) if isinstance(candidate_start, str) else int(candidate_start)
            requested_start_idx = max(0, min(candle_count, int(np.searchsorted(timestamps, req_ts, side="left"))))

        warmup_map = compute_per_coin_warmup_minutes(config, for_trade_activation=True, include_rms=False)
        default_warm = int(warmup_map.get("__default__", 0))
        global_warmup_minutes = compute_backtest_warmup_minutes(config, for_trade_activation=True, include_rms=False)

        with dataset.attach_selection() as selection:
            partial_initial_universe = False
            if selection is not None and len(timestamps) > 0 and len(selection.rows) > 0:
                initial_members = selection.values[selection.rows[min(requested_start_idx, len(selection.rows) - 1)]]
                partial_initial_universe = not bool(np.all(initial_members))
                if partial_initial_universe:
                    global_warmup_minutes = max(
                        (int(warmup_map.get(c, default_warm)) for i, c in enumerate(coins) if initial_members[i]),
                        default=1,
                    )

            global_warmup_bars = (
                int(math.ceil(global_warmup_minutes / candle_interval))
                if candle_interval > 1
                else int(global_warmup_minutes)
            )
            if global_warmup_bars == 0:
                from backtest import prep_backtest_args
                from config.entry_cooldown import uses_adverse_rms
                from config.param_paths import active_strategy_kind
                from optimization.gpu.service import (
                    _rust_automatic_warmup_bars,
                    _unstuck_spans_match_price_spans,
                )

                bot_params_list, strategy_params_list, _, _ = prep_backtest_args(config, markets, dataset.exchange)
                if any(
                    p["entry_eligible"] and p["n_positions"] > 0 and p["total_wallet_exposure_limit_ratio"] > 0
                    and uses_adverse_rms(p)
                    for pair in bot_params_list
                    for p in pair.values()
                ):
                    global_warmup_bars = 1
                else:
                    strategy_kind = active_strategy_kind(config)
                    coupled = bool(config.get("optimize", {}).get("couple_unstuck_emas", False))
                    unstuck_mode = (
                        "never"
                        if coupled and _unstuck_spans_match_price_spans(bot_params_list, strategy_params_list, strategy_kind)
                        else "gated"
                    )
                    global_warmup_bars = max(
                        1,
                        _rust_automatic_warmup_bars(
                            bot_params_list, strategy_params_list, strategy_kind=strategy_kind, unstuck=unstuck_mode
                        ),
                    )

            first_valid_indices: list[int] = []
            last_valid_indices: list[int] = []
            trade_start_indices: list[int] = []
            for coin in coins:
                coin_meta = markets.get(coin, {}) if isinstance(markets, dict) else {}
                first_1m = max(0, min(source_steps_1m, int(coin_meta.get("first_valid_index", 0)) - offset_bars))
                last_1m = max(
                    0,
                    min(source_steps_1m - 1, int(coin_meta.get("last_valid_index", source_steps_1m - 1)) - offset_bars),
                )
                first_idx = int(math.ceil(first_1m / candle_interval)) if candle_interval > 1 else first_1m
                last_idx = int(((last_1m + 1) // candle_interval) - 1) if candle_interval > 1 else last_1m
                first_idx, last_idx = min(first_idx, candle_count), min(last_idx, candle_count - 1)
                if last_idx < 0:
                    first_idx, last_idx = candle_count, 0
                first_valid_indices.append(first_idx)
                last_valid_indices.append(last_idx)

                coin_global_warm = int(warmup_map.get(coin, default_warm)) if partial_initial_universe else int(global_warmup_minutes)
                activation_warm = max(int(warmup_map.get(coin, default_warm)), coin_global_warm)
                metadata_warm = (
                    activation_warm
                    if coin_meta.get("warmup_minutes_source") == "history"
                    else int(coin_meta.get("warmup_minutes", warmup_map.get(coin, default_warm)))
                )
                warm = max(metadata_warm, coin_global_warm)
                warm_bars = int(math.ceil(warm / candle_interval)) if candle_interval > 1 else warm
                if first_idx > last_idx:
                    trade_idx = max(first_idx, requested_start_idx)
                elif requested_start_idx > last_idx:
                    trade_idx = requested_start_idx
                else:
                    trade_idx = min(last_idx, max(first_idx + warm_bars, requested_start_idx))
                trade_start_indices.append(trade_idx)

            enabled_sides = [side for side in ("long", "short") if gpu_side_enabled(config, side)]
            prepared_approvals = require_side_universe_sources(config, "approved_coins")
            approved_by_side = {
                pside: set(side_coins)
                for pside, side_coins in effective_backtest_approved_coins_by_side(
                    config, prepared_approvals=prepared_approvals
                ).items()
            }
            min_order_bar = max(max(int(global_warmup_bars), 1) + 1, requested_start_idx)
            one_day_bars = (24 * 60) // max(1, candle_interval)
            eligible_sides_by_coin: list[list[str]] = []
            exposure_eligible: list[bool] = []
            effective_trade_starts = list(trade_start_indices)
            for coin in coins:
                coin_meta = markets.get(coin, {}) if isinstance(markets, dict) else {}
                coin_override = _get_backtest_coin_override(config, markets, dataset.exchange, coin)
                override_bot = coin_override.get("bot", {}) if isinstance(coin_override, dict) else {}
                coin_key = normalize_backtest_coin(coin)
                eligible_sides = []
                for side in enabled_sides:
                    if not approval_allows_coin(
                        prepared_approvals[side], coin_key,
                        exchange=coin_meta.get("exchange") or dataset.exchange,
                        market_symbol=coin_meta.get("symbol"), members=approved_by_side[side],
                    ):
                        continue
                    override_side = override_bot.get(side, {}) if isinstance(override_bot, dict) else {}
                    fixed_wel = override_side.get("wallet_exposure_limit_ratio") if isinstance(override_side, dict) else None
                    if isinstance(fixed_wel, (int, float)) and not isinstance(fixed_wel, bool) and float(fixed_wel) == 0.0:
                        continue
                    eligible_sides.append(side)
                eligible_sides_by_coin.append(eligible_sides)
                exposure_eligible.append(bool(eligible_sides))

            def _organillo_can_open_and_fill(coin_idx: int, first_order_bar: int, last_idx: int) -> bool:
                max_fill_bar = min(last_idx, candle_count - 2)
                if first_order_bar >= max_fill_bar:
                    return False
                bars = selection.values[selection.rows[first_order_bar : max_fill_bar + 1], coin_idx]
                return bool(np.any(bars[:-1] & bars[1:]))

            if selection is not None:
                for idx, (eligible, first_idx, last_idx, trade_idx) in enumerate(
                    zip(exposure_eligible, first_valid_indices, last_valid_indices, effective_trade_starts)
                ):
                    first_order_bar = max(trade_idx, min_order_bar)
                    if eligible and first_idx <= first_order_bar < last_idx:
                        if not _organillo_can_open_and_fill(idx, first_order_bar, last_idx):
                            exposure_eligible[idx] = False

            suspect_indices = [
                idx
                for idx, (eligible, first_idx, last_idx, trade_idx) in enumerate(
                    zip(exposure_eligible, first_valid_indices, last_valid_indices, effective_trade_starts)
                )
                if eligible and 0 <= first_idx < candle_count and last_idx >= 0
                and first_idx <= max(trade_idx, min_order_bar) < last_idx
                and last_idx < candle_count - 2 and ((candle_count - 1) - last_idx) <= one_day_bars
            ]
            if suspect_indices and len(timestamps) > 0:
                from config.age_policy import inception_timestamp_ms, minimum_coin_age_days

                age_days = [minimum_coin_age_days(config, side) for side in ("long", "short")]
                age_check_indices = [
                    idx for idx in suspect_indices
                    if all(age_days[0 if s == "long" else 1] > 0.0 for s in eligible_sides_by_coin[idx])
                ]
                if age_check_indices:
                    from optimization.gpu.model import native_age_admission_indices

                    suspect_inceptions = [
                        inception_timestamp_ms(
                            (markets.get(coins[idx], {}) if isinstance(markets, dict) else {}).get("inception_timestamp_ms")
                        )
                        for idx in age_check_indices
                    ]
                    suspect_ages = native_age_admission_indices(
                        timestamps,
                        {
                            "minimum_coin_age_days": age_days,
                            "inception_timestamps_ms": suspect_inceptions,
                            "candle_interval_minutes": candle_interval,
                            "first_timestamp_ms": int(timestamps[0]),
                        },
                        len(age_check_indices),
                    )
                    for pos, idx in enumerate(age_check_indices):
                        earliest_age = min(int(suspect_ages[pos][0 if s == "long" else 1]) for s in eligible_sides_by_coin[idx])
                        effective_trade_starts[idx] = max(effective_trade_starts[idx], earliest_age)
                        if selection is not None:
                            first_order_bar = max(effective_trade_starts[idx], min_order_bar)
                            if first_valid_indices[idx] <= first_order_bar < last_valid_indices[idx]:
                                if not _organillo_can_open_and_fill(idx, first_order_bar, last_valid_indices[idx]):
                                    exposure_eligible[idx] = False

        require_no_unclosed_short_trailing_tails(
            coins=coins, candle_count=candle_count, first_valid_indices=first_valid_indices,
            last_valid_indices=last_valid_indices, trade_start_indices=effective_trade_starts,
            exposure_eligible_coins=exposure_eligible, candle_interval_minutes=candle_interval,
            global_warmup_bars=global_warmup_bars, requested_start_idx=requested_start_idx,
            scenario=scenario, exchange=dataset.exchange,
        )

    def _binding(self, label, exchange, config, markets, candles, btc, timestamps,
                 columns, span, indices, requested, index, shared_selection=None):
        if timestamps is None:
            raise ValueError("prepared GPU scenario requires actual timestamps")
        timestamps = np.asarray(timestamps)
        if timestamps.ndim != 1 or timestamps.dtype.kind not in "iu":
            raise ValueError("prepared timestamps must be a one-dimensional integer array")
        identity = _array_identity(timestamps)
        key = json.dumps(identity, sort_keys=True)
        if key not in self._timestamps:
            self._timestamps[key] = self._arrays.create_from(timestamps)[0]
        selected_metrics = requested if requested is not None else tuple(sorted(
            self.scorer.required_metrics(label) or {"backtest_completion_fraction"},
        ))
        selection_specs = {}
        if shared_selection is not None:
            if shared_selection[2] != config["backtest"].get("organillo_sha256"):
                raise ValueError("Organillo shared eligibility SHA-256 differs from the configured input; prepare again")
            selection_specs = dict(zip(("eligibility", "eligibility_rows"), shared_selection[:2]))
        elif config["backtest"].get("organillo_csv") is not None:
            from organillo import prepare_selection
            coins = config["backtest"]["coins"][exchange]
            selection = prepare_selection(config, coins, timestamps)
            selection_key = (selection.sha256, tuple(coins),
                             selection.identity["rows_sha256"], selection.identity["values_sha256"])
            if selection_key not in self._selections:
                self._selections[selection_key] = (self._arrays.create_from(selection.values)[0],
                                         self._arrays.create_from(selection.rows)[0])
            selection_specs = dict(zip(("eligibility", "eligibility_rows"), self._selections[selection_key]))
        dataset = PreparedGpuDataset(
            config=config, markets=markets, exchange=exchange, hlcvs=candles, btc=btc,
            timestamps=self._timestamps[key], timestamp_range=(0, len(timestamps)),
            candle_coins=columns, time_range=span, coin_indices=indices, metrics=selected_metrics,
            **selection_specs,
        )
        return ScenarioBinding(label, f"native:{index}", dataset)

    def register(self, service):
        if self._closed:
            raise RuntimeError("native dataset registry is closed")
        for binding in self.bindings:
            runtime = _worker_config(binding.dataset.execution_config())
            service.register_dataset(binding.dataset_id, binding.dataset.with_config(runtime))

    def close(self):
        if not self._closed:
            self._closed = True
            failure = None
            specs = list(self._timestamps.values()) + [s for pair in self._selections.values() for s in pair]
            for spec in specs:
                try:
                    self._arrays.cleanup([spec])
                except BaseException as error:
                    if failure is None:
                        failure = error
                    else:
                        logging.exception("native dataset cleanup failed after an earlier cleanup failure")
            self._timestamps.clear()
            self._selections.clear()
            if failure is not None:
                raise failure

    def __enter__(self):
        if self._closed:
            raise RuntimeError("native dataset registry is closed")
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is not None:
            try:
                self.close()
            except BaseException:
                logging.exception("native dataset cleanup failed after caller failure")
        else:
            self.close()
