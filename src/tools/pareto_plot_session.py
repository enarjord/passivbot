"""Loopback access to the CLI selector and its staged candidate export."""

from __future__ import annotations

import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import shlex
import sys
from threading import Lock
from typing import Callable
from uuid import uuid4

from config.scoring import (
    canonical_objective_key,
    objective_keys,
    objective_spec_by_key,
    parse_objective_key,
)
from pareto_explorer import (
    evaluate_selection,
    saved_objective_basis,
    export_selection_seeds,
    selection_backtest_command,
    selection_cli_args,
)

MAX_REQUEST_BYTES = 65536


class PlotSelection:
    def __init__(self, pareto_dir, candidates, specs, args, initial, metrics, output):
        self.pareto_dir = pareto_dir
        self.candidates = candidates
        self.specs = specs
        self.args = args
        self.initial = initial
        self.objective_metrics = tuple(objective_keys(initial.active_specs))
        self.output = output
        self.rows = {candidate.filename: index for index, candidate in enumerate(candidates)}
        self.limit_basis = {}
        # Outside a scenario projection, a metric scored once under its bare key may still
        # carry an explicit basis or inherit optimize.objective_scenario; its limit must
        # filter that basis, not the suite aggregate.
        saved_specs = (
            objective_spec_by_key(list(initial.scoring_specs or specs))
            if initial.scenario is None
            else {}
        )
        for item in metrics:
            key = item["key"]
            if key.startswith("stats."):
                _, metric, reducer = key.split(".")
                self.limit_basis[key] = {"metric": metric, "reducer": reducer}
                continue
            metric, reducer, scenario = parse_objective_key(key)
            saved = saved_specs.get(key)
            if reducer is None and scenario is None and saved is not None:
                basis = saved_objective_basis(saved, candidates)
                if basis is not None and basis.scenario is not None:
                    scenario = basis.scenario
                else:
                    reducer = saved.reducer
            if reducer is not None:
                self.limit_basis[key] = {"metric": metric, "reducer": reducer}
            elif scenario is not None:
                self.limit_basis[key] = {"metric": metric, "scenario": scenario}
            else:
                self.limit_basis[key] = {"metric": key}
        if args.path and Path(args.path).expanduser().is_file():
            self.source = Path(args.path).expanduser().absolute()
        else:
            self.source = pareto_dir
        self.evaluate = lru_cache(maxsize=4)(self._evaluate)

    def limit_keys(self, limits):
        if not isinstance(limits, list) or len(limits) > len(self.limit_basis):
            raise ValueError("Expected a list of plot limits.")
        keys = []
        used = set()
        for limit in limits:
            if not isinstance(limit, dict):
                raise ValueError("Expected an object for each plot limit.")
            key, mode, value = (limit.get(field) for field in ("key", "mode", "value"))
            if (
                not isinstance(key, str)
                or key not in self.limit_basis
                or key in used
                or mode not in ("floor", "ceiling")
                or type(value) not in (int, float)
                or abs(value) > sys.float_info.max
                or not math.isfinite(value)
            ):
                raise ValueError("Plot limits require a distinct saved metric and a finite floor or ceiling.")
            used.add(key)
            keys.append((key, mode, value))
        return tuple(keys)

    def objective_keys(self, objectives):
        if objectives is None:
            return self.objective_metrics
        if (
            not isinstance(objectives, list)
            or not objectives
            or len(objectives) > len(self.objective_metrics)
            or any(not isinstance(metric, str) or metric not in self.objective_metrics for metric in objectives)
            or len(set(objectives)) != len(objectives)
        ):
            raise ValueError("Choose at least one distinct launch scoring objective.")
        enabled = set(objectives)
        # Retain launch order, including lexicographic priority.
        return tuple(metric for metric in self.objective_metrics if metric in enabled)

    def _evaluate(self, limits, objectives):
        entries = [
            json.dumps({
                **self.limit_basis[key],
                "penalize_if": "less_than" if mode == "floor" else "greater_than",
                "value": value,
            })
            for key, mode, value in limits
        ]
        args = argparse.Namespace(**vars(self.args))
        args.limit_entries = [*(args.limit_entries or []), *entries]
        subset = objectives != self.objective_metrics
        if subset:
            objective_list = ",".join(objectives)
            if args.priority is not None:
                args.priority = objective_list
            else:
                args.objectives = objective_list
            for option in ("weight", "target", "scale"):
                pairs = getattr(args, option) or []
                setattr(args, option, [
                    pair
                    for pair in pairs
                    if canonical_objective_key(pair.rpartition("=")[0]) in objectives
                ])
        evaluation = evaluate_selection(self.candidates, self.specs, args) if entries or subset else self.initial
        return args, evaluation

    def result(self, limits=(), *, objectives=None, export=False):
        objectives = self.objective_metrics if objectives is None else objectives
        args, evaluation = self.evaluate(limits, objectives)
        candidate = evaluation.result.candidate
        result = {
            "selected": candidate.filename,
            "retained": [self.rows[item.filename] for item in evaluation.filtered_candidates],
            "method": evaluation.result.method,
            "objective_count": len(evaluation.active_specs),
            "objectives": list(objective_keys(evaluation.active_specs)),
            "selection_command": shlex.join([
                "passivbot", "tool", "pareto", str(self.source), *selection_cli_args(args)
            ]),
            "backtest_command": selection_backtest_command(candidate, evaluation.scenario),
        }
        if export:
            output = self.output.parent / f"{self.output.stem}-seeds-{uuid4().hex[:12]}"
            directory = export_selection_seeds(output, self.pareto_dir, evaluation)
            limits_for_optimizer = []
            for entry in evaluation.active_limits:
                limit = dict(entry)
                if evaluation.scenario is not None and "scenario" not in limit:
                    # A projected scenario has one observation. Its mean is the
                    # scenario value, which the optimizer accepts without a reducer.
                    limit.pop("reducer", None)
                    limit["scenario"] = evaluation.scenario
                limits_for_optimizer.append(limit)
            result.update(
                seed_directory=str(directory),
                optimize_command=shlex.join([
                    "passivbot", "optimize", str(candidate.path),
                    "--start", str(directory), "--limits", json.dumps(limits_for_optimizer),
                ]),
            )
        return result


def selection_server(selection: PlotSelection, render: Callable[[dict], str]):
    route = "/" + secrets.token_urlsafe(24)
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, format, *args):
            pass

        def respond(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # The browser can leave the page while a request is running.
                return

        def do_GET(self):
            if self.headers.get("Host") != host or self.path != route:
                self.send_error(404)
                return
            self.respond(200, page, "text/html; charset=utf-8")

        def do_POST(self):
            if self.headers.get("Host") != host or self.path != route + "/selection":
                self.send_error(404)
                return
            if self.headers.get("Origin") != "http://" + host:
                self.send_error(403)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_error(415)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_REQUEST_BYTES:
                    raise ValueError("Invalid plot selection request size.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict) or type(data.get("export")) is not bool:
                    raise ValueError("Invalid plot selection request.")
                keys = selection.limit_keys(data.get("limits"))
                objectives = selection.objective_keys(data.get("objectives"))
                with lock:
                    result = selection.result(keys, objectives=objectives, export=data["export"])
                status = 200
            except (ValueError, OSError, RecursionError) as error:
                result = {"error": str(error)}
                status = 400
            self.respond(status, json.dumps(result, allow_nan=False).encode("utf-8"), "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host = f"127.0.0.1:{server.server_port}"
    try:
        page = render({"endpoint": route + "/selection", "initial": selection.result()}).encode("utf-8")
    except Exception:
        server.server_close()
        raise
    return server, "http://" + host + route
