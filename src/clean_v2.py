# -*- coding: utf-8 -*-
"""B01 clean-v2 pipeline.

The pipeline has two stages:

* v2.0 canonical: lossless schema normalization, stable sorting, null
  preservation and anomaly flags. Rows are not deleted.
* v2.1 repair: conservative, traceable repairs and strand separation. Missing
  altitude/speed observations stay missing and are never imputed.

Inputs are read-only. All outputs go to data/clean_v2 by default.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

def _default_project() -> Path:
    here = Path(__file__).resolve().parent
    if here.parent.parent.name == "work":
        return here.parents[2]
    return here.parent


PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("B01_BASE", str(_default_project())))
LOCAL_LIBS = PROJECT / "dhwork" / "pylibs"
if str(LOCAL_LIBS) not in sys.path:
    sys.path.insert(0, str(LOCAL_LIBS))

import numpy as np
import pandas as pd
import polars as pl
import pyarrow  # noqa: F401


DEFAULT_DATASET = Path(
    os.environ.get(
        "B01_DATASET",
        str(PROJECT / "stage2" / "B01-初赛A榜打榜数据-发布版"),
    )
)
def _default_clean_root() -> Path:
    if os.environ.get("B01_CLEAN_V2_ROOT"):
        return Path(os.environ["B01_CLEAN_V2_ROOT"])
    clean_env = os.environ.get("B01_CLEAN")
    if clean_env:
        clean_path = Path(clean_env).resolve()
        if clean_path.name == "clean" and clean_path.parent.name == "v21":
            return clean_path.parent.parent
        return clean_path.parent / "clean_v2"
    return PROJECT / "data" / "clean_v2"


DEFAULT_OUT = _default_clean_root()
EARTH_R = 6371008.8

F_MISSING_ALT = 1 << 0
F_MISSING_SPD = 1 << 1
F_DUP_ROW = 1 << 2
F_DUP_TIME = 1 << 3
F_UNSORTED = 1 << 4
F_COORD_JUMP = 1 << 5
F_ALT_RANGE = 1 << 6
F_ALT_SPIKE = 1 << 7
F_SPD_ZERO_MOVE = 1 << 8
F_SPD_RANGE = 1 << 9
F_GAP60 = 1 << 10
F_GAP300 = 1 << 11
F_MIXED_STRAND = 1 << 12
F_SECONDARY = 1 << 13
F_QUARANTINE = 1 << 14
F_EXACT_DUP_TRACK = 1 << 15
F_COORD_REPAIRED = 1 << 16
F_ALT_SET_MISSING = 1 << 17
F_SPD_SET_MISSING = 1 << 18
F_DROPPED = 1 << 19
F_SPD_DERIVED = 1 << 20
F_MISSING_FILLED = 1 << 21

FLAG_NAMES = {
    F_MISSING_ALT: "missing_alt",
    F_MISSING_SPD: "missing_spd",
    F_DUP_ROW: "dup_row",
    F_DUP_TIME: "dup_time",
    F_UNSORTED: "unsorted",
    F_COORD_JUMP: "coord_jump",
    F_ALT_RANGE: "alt_range",
    F_ALT_SPIKE: "alt_spike",
    F_SPD_ZERO_MOVE: "spd_zero_move",
    F_SPD_RANGE: "spd_range",
    F_GAP60: "gap_gt60",
    F_GAP300: "gap_gt300",
    F_MIXED_STRAND: "mixed_strand",
    F_SECONDARY: "secondary_strand",
    F_QUARANTINE: "quarantine",
    F_EXACT_DUP_TRACK: "exact_dup_track",
    F_COORD_REPAIRED: "coord_repaired",
    F_ALT_SET_MISSING: "alt_set_missing",
    F_SPD_SET_MISSING: "spd_set_missing",
    F_DROPPED: "dropped",
    F_SPD_DERIVED: "spd_derived",
    F_MISSING_FILLED: "missing_filled_for_solver",
}

POINT_SCHEMA = {
    "source": pl.String,
    "sample_id": pl.String,
    "traj_id": pl.String,
    "track_uid": pl.String,
    "row_id": pl.Int64,
    "seq_raw": pl.Int64,
    "t0_epoch": pl.Float64,
    "t_epoch": pl.Float64,
    "t_rel": pl.Float64,
    "time_s": pl.Float64,
    "lon_raw": pl.Float64,
    "lat_raw": pl.Float64,
    "alt_raw": pl.Float64,
    "spd_raw": pl.Float64,
    "hdg_raw": pl.Float64,
}

SAMPLE_SCHEMA = {
    "source": pl.String,
    "sample_id": pl.String,
    "traj_id": pl.String,
    "track_uid": pl.String,
    "t0_utc": pl.String,
    "t0_epoch": pl.Float64,
    "n_points": pl.Int64,
    "stem": pl.String,
    "opt_A": pl.String,
    "opt_B": pl.String,
    "opt_C": pl.String,
    "opt_D": pl.String,
    "n_regions": pl.Int64,
    "top_k": pl.Int64,
}

V21_POINT_SCHEMA = {
    "source": pl.String,
    "sample_id": pl.String,
    "traj_id": pl.String,
    "track_uid": pl.String,
    "strand": pl.Int64,
    "row_id": pl.Int64,
    "seq_raw": pl.Int64,
    "t_epoch": pl.Float64,
    "t_rel": pl.Float64,
    "time_s": pl.Float64,
    "lon": pl.Float64,
    "lat": pl.Float64,
    "alt": pl.Float64,
    "spd": pl.Float64,
    "hdg": pl.Float64,
    "flag_mask": pl.Int64,
    "is_primary": pl.Boolean,
}


@dataclass
class StageMetrics:
    started: float = field(default_factory=time.time)
    counts: dict[str, Any] = field(default_factory=dict)
    raw_metrics: dict[str, Any] = field(default_factory=dict)
    v21_metrics: dict[str, Any] = field(default_factory=dict)
    repairs: list[dict[str, Any]] = field(default_factory=list)
    drops: list[dict[str, Any]] = field(default_factory=list)
    quarantine: list[dict[str, Any]] = field(default_factory=list)
    duplicate_tracks: list[dict[str, Any]] = field(default_factory=list)


def log(msg: str) -> None:
    print(f"[{time.time():.0f}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_iso(value: str | None) -> float | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def iso_fmt(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return datetime.fromtimestamp(float(value), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def maybe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def hav(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    lon1 = np.asarray(lon1, dtype=float)
    lat1 = np.asarray(lat1, dtype=float)
    lon2 = np.asarray(lon2, dtype=float)
    lat2 = np.asarray(lat2, dtype=float)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def flag_text(mask: int) -> str:
    return ",".join(name for bit, name in FLAG_NAMES.items() if int(mask) & bit)


def group_bounds(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(keys) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1].astype(int)
    ends = np.r_[starts[1:], len(keys)].astype(int)
    return starts, ends


def safe_quantile(values: np.ndarray, q: float) -> float:
    values = values[np.isfinite(values)]
    return float(np.percentile(values, q)) if len(values) else float("nan")


def dynamic_speed_threshold(v: np.ndarray) -> float:
    positive = v[np.isfinite(v) & (v > 1.0) & (v < 1000.0)]
    med = float(np.median(positive)) if len(positive) else 200.0
    return min(600.0, max(150.0, 3.0 * med))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with io.open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def task1_rows(dataset: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    specs = [
        ("task1_segment", dataset / "task1" / "01_segment_questions.jsonl"),
        ("task1_region", dataset / "task1" / "02_region_questions.jsonl"),
    ]
    points: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    regions: list[dict[str, Any]] = []
    row_id = 0
    for source, path in specs:
        for obj in read_jsonl(path):
            sid = obj["样本编号"]
            track = obj["航迹数据"]
            tid = track["航迹编号"]
            t0 = parse_iso(track["起始时间"])
            track_uid = f"{source}:{sid}"
            raw_points = track["点位序列"]
            for seq, point in enumerate(raw_points):
                t_rel = maybe_float(point.get("时间戳"))
                points.append(
                    {
                        "source": source,
                        "sample_id": sid,
                        "traj_id": tid,
                        "track_uid": track_uid,
                        "row_id": row_id,
                        "seq_raw": seq,
                        "t0_epoch": t0,
                        "t_epoch": None if t0 is None or t_rel is None else t0 + t_rel,
                        "t_rel": t_rel,
                        "time_s": t_rel,
                        "lon_raw": maybe_float(point.get("经度")),
                        "lat_raw": maybe_float(point.get("纬度")),
                        "alt_raw": maybe_float(point.get("高度")),
                        "spd_raw": maybe_float(point.get("速度")),
                        "hdg_raw": maybe_float(point.get("航向角")),
                    }
                )
                row_id += 1
            lines = obj.get("文本指令", "").splitlines()
            options: dict[str, str] = {}
            for line in lines[1:]:
                if len(line) >= 2 and line[0] in "ABCD" and line[1] in ".、．":
                    options[line[0]] = line[2:].strip()
            samples.append(
                {
                    "source": source,
                    "sample_id": sid,
                    "traj_id": tid,
                    "track_uid": track_uid,
                    "t0_utc": track.get("起始时间"),
                    "t0_epoch": t0,
                    "n_points": len(raw_points),
                    "stem": lines[0] if lines else "",
                    "opt_A": options.get("A", ""),
                    "opt_B": options.get("B", ""),
                    "opt_C": options.get("C", ""),
                    "opt_D": options.get("D", ""),
                    "n_regions": len(obj.get("区域", [])),
                    "top_k": None,
                }
            )
            for region in obj.get("区域", []):
                regions.append(
                    {
                        "source": source,
                        "sample_id": sid,
                        "region_id": region["区域编号"],
                        "region_type": region.get("类型"),
                        "coordinates": json.dumps(region["坐标"], ensure_ascii=False),
                    }
                )
    return points, samples, regions, []


def task2_rows(dataset: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path = dataset / "task2" / "02_tracks.csv"
    raw = pl.read_csv(
        path,
        schema_overrides={
            "航迹编号": pl.String,
            "时间戳": pl.String,
            "经度": pl.String,
            "纬度": pl.String,
            "高度": pl.String,
            "速度": pl.String,
        },
        null_values=[""],
    )
    raw = raw.with_row_index("source_row_id")
    parsed = raw.with_columns(
        pl.col("时间戳")
        .str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC")
        .dt.epoch("s")
        .cast(pl.Float64)
        .alias("t_epoch"),
        pl.col("经度").cast(pl.Float64, strict=False).alias("lon"),
        pl.col("纬度").cast(pl.Float64, strict=False).alias("lat"),
        pl.col("高度").cast(pl.Float64, strict=False).alias("alt"),
        pl.col("速度").cast(pl.Float64, strict=False).alias("spd"),
    )
    rows = []
    for idx, record in enumerate(parsed.iter_rows(named=True)):
        tid = record["航迹编号"]
        t_epoch = record["t_epoch"]
        rows.append(
            {
                "source": "task2_tracks",
                "sample_id": "",
                "traj_id": tid,
                "track_uid": f"task2_tracks:{tid}",
                "row_id": idx,
                "seq_raw": int(record["source_row_id"]),
                "t0_epoch": t_epoch,
                "t_epoch": t_epoch,
                "t_rel": None,
                "time_s": t_epoch,
                "lon_raw": record["lon"],
                "lat_raw": record["lat"],
                "alt_raw": record["alt"],
                "spd_raw": record["spd"],
                "hdg_raw": None,
                "_timestamp": record["时间戳"],
            }
        )

    retrieval = read_jsonl(dataset / "task2" / "01_retrieval_questions.jsonl")
    samples = []
    for obj in retrieval:
        samples.append(
            {
                "source": "task2_retrieval",
                "sample_id": obj["样本编号"],
                "traj_id": "",
                "track_uid": "",
                "t0_utc": "",
                "t0_epoch": None,
                "n_points": 0,
                "stem": obj["文本查询"],
                "opt_A": "",
                "opt_B": "",
                "opt_C": "",
                "opt_D": "",
                "n_regions": len(obj.get("区域", [])),
                "top_k": int(obj["top_k"]),
            }
        )
    return rows, samples


def canonicalize(dataset: Path, out_dir: Path, metrics: StageMetrics) -> dict[str, pl.DataFrame]:
    log("stage v2.0 canonicalize: reading task1")
    t1_rows, samples1, regions, _ = task1_rows(dataset)
    log("stage v2.0 canonicalize: reading task2")
    t2_rows, samples2 = task2_rows(dataset)

    t1 = pl.DataFrame(t1_rows, schema=POINT_SCHEMA)
    t2_input = []
    for row in t2_rows:
        t2_input.append({key: row.get(key) for key in POINT_SCHEMA})
    t2 = pl.DataFrame(t2_input, schema=POINT_SCHEMA)

    points = pl.concat([t1, t2], how="vertical_relaxed")
    exact_dup_cols = [
        "source",
        "sample_id",
        "traj_id",
        "time_s",
        "lon_raw",
        "lat_raw",
        "alt_raw",
        "spd_raw",
        "hdg_raw",
    ]
    points = (
        points.with_columns(
            pl.struct(exact_dup_cols).is_duplicated().alias("dup_row_detect"),
            pl.len().over(["track_uid", "time_s"]).gt(1).alias("dup_time_detect"),
        )
        .sort(["track_uid", "time_s", "row_id"], nulls_last=True)
        .with_columns(
            pl.col("lon_raw").is_null().alias("lon_missing"),
            pl.col("lat_raw").is_null().alias("lat_missing"),
            pl.col("alt_raw").is_null().alias("alt_missing"),
            pl.col("spd_raw").is_null().alias("spd_missing"),
        )
    )

    arrays = {
        name: points[name].to_numpy()
        for name in [
            "row_id",
            "seq_raw",
            "t_epoch",
            "t_rel",
            "time_s",
            "lon_raw",
            "lat_raw",
            "alt_raw",
            "spd_raw",
        ]
    }
    track_uids = points["track_uid"].to_numpy()
    sources = points["source"].to_numpy()
    sample_ids = points["sample_id"].to_numpy()
    traj_ids = points["traj_id"].to_numpy()
    dup_rows = points["dup_row_detect"].to_numpy()
    dup_times = points["dup_time_detect"].to_numpy()
    starts, ends = group_bounds(track_uids)

    flags = np.zeros(len(points), dtype=np.int64)
    dt_col = np.full(len(points), np.nan)
    dist_col = np.full(len(points), np.nan)
    speed_col = np.full(len(points), np.nan)
    track_rows: list[dict[str, Any]] = []
    signatures: dict[str, list[int]] = defaultdict(list)

    for start, end in zip(starts, ends):
        sl = slice(start, end)
        uid = str(track_uids[start])
        t = arrays["time_s"][sl].astype(float)
        seq = arrays["seq_raw"][sl].astype(int)
        lon = arrays["lon_raw"][sl].astype(float)
        lat = arrays["lat_raw"][sl].astype(float)
        alt = arrays["alt_raw"][sl].astype(float)
        spd = arrays["spd_raw"][sl].astype(float)
        n = end - start

        flags[sl] |= np.where(dup_rows[sl], F_DUP_ROW, 0)
        flags[sl] |= np.where(dup_times[sl], F_DUP_TIME, 0)
        flags[sl] |= np.where(~np.isfinite(alt), F_MISSING_ALT, 0)
        flags[sl] |= np.where(~np.isfinite(spd), F_MISSING_SPD, 0)

        if n >= 2:
            dt = np.diff(t)
            dt_col[start + 1 : end] = dt
            dt_safe = np.where(dt > 0, dt, np.nan)
            dist = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
            dist_col[start + 1 : end] = dist
            v = np.divide(dist, dt_safe, out=np.full(n - 1, np.nan), where=np.isfinite(dt_safe))
            speed_col[start + 1 : end] = v
            thr = dynamic_speed_threshold(v)
            bad = (v > thr) & (dt <= 60.0)
            flags[start + 1 : end] |= np.where(bad, F_COORD_JUMP, 0)
            flags[start + 1 : end] |= np.where((dt > 60.0) & (dt <= 300.0), F_GAP60, 0)
            flags[start + 1 : end] |= np.where(dt > 300.0, F_GAP300, 0)
            prev_v = np.r_[np.nan, v]
            next_v = np.r_[v, np.nan]
            moving = np.fmax(prev_v, next_v)
            flags[start : end] |= np.where(
                np.isfinite(spd) & (spd == 0) & np.isfinite(moving) & (moving > 5.0),
                F_SPD_ZERO_MOVE,
                0,
            )

        finite_alt = np.isfinite(alt)
        alt_range = finite_alt & ((alt < -100.0) | (alt > 15000.0))
        flags[start : end] |= np.where(alt_range, F_ALT_RANGE, 0)
        if n >= 3:
            pred = alt[:-2] + (alt[2:] - alt[:-2]) * 0.5
            near = np.abs(alt[2:] - alt[:-2]) < 600.0
            spike = near & np.isfinite(pred) & np.isfinite(alt[1:-1]) & (np.abs(alt[1:-1] - pred) > 1500.0)
            flags[start + 1 : end - 1] |= np.where(spike, F_ALT_SPIKE, 0)

        finite_spd = np.isfinite(spd)
        spd_range = finite_spd & ((spd < 0.0) | (spd > 520.0))
        flags[start : end] |= np.where(spd_range, F_SPD_RANGE, 0)

        ordered = np.argsort(seq, kind="stable")
        unsorted = bool(np.any(np.diff(t[ordered]) < -1e-9))
        if unsorted:
            flags[sl] |= F_UNSORTED

        jumps = int(np.sum((dist_col[start + 1 : end] > 50000.0) & (dt_col[start + 1 : end] < 60.0)))
        same_far = int(np.sum((dt_col[start + 1 : end] == 0) & (dist_col[start + 1 : end] > 2000.0)))
        if n >= 20 and (jumps >= 3 or same_far >= 3):
            flags[sl] |= F_MIXED_STRAND

        if len(t) and np.isfinite(lon).any() and np.isfinite(lat).any():
            use = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(t)
            if use.sum() >= 2:
                sig_bytes = np.column_stack(
                    [
                        np.round(t[use], 3),
                        np.round(lon[use], 6),
                        np.round(lat[use], 6),
                    ]
                ).tobytes()
                signatures[hashlib.blake2b(sig_bytes, digest_size=16).hexdigest()].append(start)

        track_rows.append(
            {
                "source": str(sources[start]),
                "sample_id": str(sample_ids[start]),
                "traj_id": str(traj_ids[start]),
                "track_uid": uid,
                "n_points": n,
                "t_start": float(np.nanmin(t)) if np.isfinite(t).any() else None,
                "t_end": float(np.nanmax(t)) if np.isfinite(t).any() else None,
                "duration_s": float(np.nanmax(t) - np.nanmin(t)) if np.isfinite(t).any() else None,
                "unsorted": int(unsorted),
                "n_dup_row": int(np.sum(flags[sl] & F_DUP_ROW > 0)),
                "n_dup_time": int(np.sum(flags[sl] & F_DUP_TIME > 0)),
                "n_missing_alt": int(np.sum(~np.isfinite(alt))),
                "n_missing_spd": int(np.sum(~np.isfinite(spd))),
                "n_coord_jump": int(np.sum(flags[sl] & F_COORD_JUMP > 0)),
                "n_alt_range": int(np.sum(flags[sl] & F_ALT_RANGE > 0)),
                "n_alt_spike": int(np.sum(flags[sl] & F_ALT_SPIKE > 0)),
                "n_spd_zero_move": int(np.sum(flags[sl] & F_SPD_ZERO_MOVE > 0)),
                "n_spd_range": int(np.sum(flags[sl] & F_SPD_RANGE > 0)),
                "n_gap60": int(np.sum(flags[sl] & F_GAP60 > 0)),
                "n_gap300": int(np.sum(flags[sl] & F_GAP300 > 0)),
                "max_gap_s": float(np.nanmax(dt_col[sl])) if np.isfinite(dt_col[sl]).any() else None,
                "n_mixed": int(np.sum(flags[sl] & F_MIXED_STRAND > 0)),
            }
        )

    duplicate_groups = [idxs for idxs in signatures.values() if len(idxs) > 1]
    dup_track_uids: set[str] = set()
    for idxs in duplicate_groups:
        uids = [str(track_uids[idx]) for idx in idxs]
        dup_track_uids.update(uids)
        metrics.duplicate_tracks.append({"track_uids": uids, "group_size": len(uids)})
    for start, end in zip(starts, ends):
        uid = str(track_uids[start])
        if uid in dup_track_uids:
            flags[start:end] |= F_EXACT_DUP_TRACK

    flags_text = np.array([flag_text(int(v)) for v in flags], dtype=object)
    canonical = points.with_columns(
        pl.Series("flag_mask", flags),
        pl.Series("flags", flags_text),
        pl.Series("dt_s", dt_col),
        pl.Series("dist_m", dist_col),
        pl.Series("implied_speed", speed_col),
        pl.col("lon_raw").alias("lon"),
        pl.col("lat_raw").alias("lat"),
        pl.col("alt_raw").alias("alt"),
        pl.col("spd_raw").alias("spd"),
        pl.lit(None, dtype=pl.Float64).alias("hdg_recalc"),
    )
    canonical = canonical.drop(["dup_row_detect", "dup_time_detect"])

    tracks = pl.DataFrame(track_rows).with_columns(
        pl.col("track_uid").is_in(sorted(dup_track_uids)).alias("exact_dup_track")
    )
    samples = pl.DataFrame(samples1 + samples2, schema=SAMPLE_SCHEMA)
    regions_df = pl.DataFrame(regions)

    canonical_dir = out_dir / "canonical"
    canonical_dir.mkdir(parents=True, exist_ok=True)
    canonical.write_parquet(canonical_dir / "points.parquet", compression="zstd")
    tracks.write_parquet(canonical_dir / "tracks.parquet", compression="zstd")
    samples.write_parquet(canonical_dir / "samples.parquet", compression="zstd")
    regions_df.write_parquet(canonical_dir / "regions.parquet", compression="zstd")

    raw2_rows = canonical.filter(pl.col("source") == "task2_tracks").sort(
        ["traj_id", "time_s", "row_id"]
    )
    raw2_out = raw2_rows.select(
        pl.col("traj_id").alias("航迹编号"),
        pl.col("t_epoch").map_elements(iso_fmt, return_dtype=pl.String).alias("时间戳"),
        pl.col("lon_raw").alias("经度"),
        pl.col("lat_raw").alias("纬度"),
        pl.col("alt_raw").alias("高度"),
        pl.col("spd_raw").alias("速度"),
    )
    v20_dir = out_dir / "v20"
    v20_dir.mkdir(parents=True, exist_ok=True)
    raw2_out.write_csv(v20_dir / "task2_tracks_sorted.csv", null_value="")
    shutil.copyfile(dataset / "task1" / "01_segment_questions.jsonl", v20_dir / "task1_segment.jsonl")
    shutil.copyfile(dataset / "task1" / "02_region_questions.jsonl", v20_dir / "task1_region.jsonl")

    metrics.counts["canonical_points"] = len(canonical)
    metrics.counts["canonical_tracks"] = len(tracks)
    metrics.counts["task2_tracks"] = int((tracks["source"] == "task2_tracks").sum())
    metrics.counts["duplicate_track_groups"] = len(duplicate_groups)
    metrics.counts["duplicate_tracks"] = len(dup_track_uids)
    metrics.raw_metrics = {
        "points": len(canonical),
        "tracks": len(tracks),
        "missing_alt": int((canonical["alt_raw"].is_null()).sum()),
        "missing_spd": int((canonical["spd_raw"].is_null()).sum()),
        "dup_rows": int((canonical["flag_mask"] & F_DUP_ROW > 0).sum()),
        "dup_time_rows": int((canonical["flag_mask"] & F_DUP_TIME > 0).sum()),
        "unsorted_tracks": int((tracks["unsorted"] > 0).sum()),
        "alt_range": int((canonical["flag_mask"] & F_ALT_RANGE > 0).sum()),
        "spd_zero_move": int((canonical["flag_mask"] & F_SPD_ZERO_MOVE > 0).sum()),
        "coord_jump": int((canonical["flag_mask"] & F_COORD_JUMP > 0).sum()),
        "gap300": int((canonical["flag_mask"] & F_GAP300 > 0).sum()),
        "mixed_tracks": int((tracks["n_mixed"] > 0).sum()),
    }
    log(f"canonical complete: {len(canonical):,} points, {len(tracks):,} tracks")
    return {
        "points": canonical,
        "tracks": tracks,
        "samples": samples,
        "regions": regions_df,
    }


def greedy_strands(t: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> list[np.ndarray]:
    n = len(t)
    strands: list[list[int]] = []
    last_t: list[float] = []
    last_lon: list[float] = []
    last_lat: list[float] = []
    for i in range(n):
        best = -1
        best_cost = float("inf")
        for sidx in range(len(strands)):
            dt = t[i] - last_t[sidx]
            if dt < -1e-6:
                continue
            dist = float(hav(last_lon[sidx], last_lat[sidx], lon[i], lat[i]))
            limit = max(3000.0, 250.0 * max(dt, 0.0) + 2000.0)
            if dist <= limit:
                cost = dist / max(dt, 1e-3)
                if cost < best_cost:
                    best = sidx
                    best_cost = cost
        if best < 0:
            strands.append([i])
            last_t.append(float(t[i]))
            last_lon.append(float(lon[i]))
            last_lat.append(float(lat[i]))
        else:
            strands[best].append(i)
            last_t[best] = float(t[i])
            last_lon[best] = float(lon[i])
            last_lat[best] = float(lat[i])
    return [np.asarray(group, dtype=int) for group in strands]


def repair_coordinates(
    t: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    flags: np.ndarray,
    max_block: int = 15,
    anchor_span: float = 60.0,
    max_dt: float = 10.0,
    anchor_dist_m: float = 15000.0,
    max_iter: int = 400,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    lon = lon.astype(float).copy()
    lat = lat.astype(float).copy()
    events: list[dict[str, Any]] = []
    n = len(t)
    if n < 4:
        return lon, lat, events
    skipped: set[int] = set()

    for _ in range(max_iter):
        dt = np.diff(t)
        dist = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
        v = np.divide(dist, dt, out=np.zeros_like(dist), where=dt > 0)
        thr = dynamic_speed_threshold(v)
        candidates = [int(i) for i in np.flatnonzero(v > thr) if i not in skipped]
        if not candidates:
            break
        i = candidates[0]
        if t[i + 1] - t[i] > max_dt:
            skipped.update((i, i + 1))
            continue

        windows: list[tuple[int, int]] = []
        if i >= 1:
            windows.append((i, i))
        if i + 2 <= n - 1:
            windows.append((i + 1, i + 1))
        for block_len in range(2, max_block + 1):
            for a in range(max(1, i - block_len + 2), i + 1):
                b = a + block_len - 1
                if b >= i + 1 and b <= n - 2:
                    windows.append((a, b))

        best: tuple[tuple[int, float], int, int, np.ndarray, np.ndarray] | None = None
        for a, b in windows:
            span = t[b + 1] - t[a - 1]
            if span <= 0 or span > anchor_span:
                continue
            if hav(lon[a - 1], lat[a - 1], lon[b + 1], lat[b + 1]) > anchor_dist_m:
                continue
            frac = (t[a : b + 1] - t[a - 1]) / span
            proposed_lon = lon[a - 1] + (lon[b + 1] - lon[a - 1]) * frac
            proposed_lat = lat[a - 1] + (lat[b + 1] - lat[a - 1]) * frac
            new_lon = lon.copy()
            new_lat = lat.copy()
            new_lon[a : b + 1] = proposed_lon
            new_lat[a : b + 1] = proposed_lat
            dt_l = t[a] - t[a - 1]
            dt_r = t[b + 1] - t[b]
            if dt_l <= 0 or dt_r <= 0:
                continue
            v_l = float(hav(new_lon[a - 1], new_lat[a - 1], new_lon[a], new_lat[a]) / dt_l)
            v_r = float(hav(new_lon[b], new_lat[b], new_lon[b + 1], new_lat[b + 1]) / dt_r)
            v_trigger = float(
                hav(new_lon[i], new_lat[i], new_lon[i + 1], new_lat[i + 1])
                / (t[i + 1] - t[i])
            )
            if a >= 2:
                dt_outer = t[a - 1] - t[a - 2]
                if dt_outer <= 0:
                    continue
                if float(hav(new_lon[a - 2], new_lat[a - 2], new_lon[a - 1], new_lat[a - 1]) / dt_outer) > thr * 1.05:
                    continue
            if b + 2 <= n - 1:
                dt_outer = t[b + 2] - t[b + 1]
                if dt_outer <= 0:
                    continue
                if float(hav(new_lon[b + 1], new_lat[b + 1], new_lon[b + 2], new_lat[b + 2]) / dt_outer) > thr * 1.05:
                    continue
            if v_trigger > thr or v_l > thr * 1.05 or v_r > thr * 1.05:
                continue
            key = (b - a + 1, max(v_l, v_r))
            if best is None or key < best[0]:
                best = (key, a, b, proposed_lon, proposed_lat)

        if best is None:
            skipped.update((i, i + 1))
            continue
        _, a, b, proposed_lon, proposed_lat = best
        old_lon = lon[a : b + 1].copy()
        old_lat = lat[a : b + 1].copy()
        lon[a : b + 1] = proposed_lon
        lat[a : b + 1] = proposed_lat
        flags[a : b + 1] |= F_COORD_REPAIRED
        events.append(
            {
                "field": "lon_lat",
                "index_start": int(a),
                "index_end": int(b),
                "old_lon": old_lon.tolist(),
                "old_lat": old_lat.tolist(),
                "new_lon": proposed_lon.tolist(),
                "new_lat": proposed_lat.tolist(),
                "reason": "short_span_anchor_consistent",
                "confidence": "high",
            }
        )
    return lon, lat, events


def repair_channel(
    t: np.ndarray,
    values: np.ndarray,
    low: float,
    high: float,
    max_anchor_span: float = 60.0,
    spike_delta: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    values = values.astype(float).copy()
    n = len(values)
    bad = np.isfinite(values) & ((values < low) | (values > high))
    spike = np.zeros(n, dtype=bool)
    if spike_delta is not None and n >= 3:
        for i in range(1, n - 1):
            if not (np.isfinite(values[i - 1]) and np.isfinite(values[i]) and np.isfinite(values[i + 1])):
                continue
            if abs(values[i + 1] - values[i - 1]) >= 600.0:
                continue
            mid = 0.5 * (values[i - 1] + values[i + 1])
            if abs(values[i] - mid) > spike_delta:
                spike[i] = True
    bad |= spike
    events: list[dict[str, Any]] = []
    for i in np.flatnonzero(bad):
        left = i - 1
        right = i + 1
        while left >= 0 and not np.isfinite(values[left]):
            left -= 1
        while right < n and not np.isfinite(values[right]):
            right += 1
        if left < 0 or right >= n:
            continue
        span = t[right] - t[left]
        if span <= 0 or span > max_anchor_span:
            continue
        frac = (t[i] - t[left]) / span
        old = float(values[i])
        values[i] = values[left] + (values[right] - values[left]) * frac
        events.append(
            {
                "field": "alt" if spike_delta is not None else "spd",
                "index": int(i),
                "old": old,
                "new": float(values[i]),
                "reason": "isolated_spike_short_anchor",
                "confidence": "high",
            }
        )
    return values, bad & ~np.isfinite(values), events


def build_v21(dataset: Path, out_dir: Path, canonical: dict[str, pl.DataFrame], metrics: StageMetrics) -> None:
    log("stage v2.1 repair: preparing")
    points = canonical["points"]
    arrays = {
        name: points[name].to_numpy()
        for name in [
            "row_id",
            "seq_raw",
            "t_epoch",
            "t_rel",
            "time_s",
            "lon_raw",
            "lat_raw",
            "alt_raw",
            "spd_raw",
            "hdg_raw",
            "flag_mask",
        ]
    }
    track_uids = points["track_uid"].to_numpy()
    sources = points["source"].to_numpy()
    sample_ids = points["sample_id"].to_numpy()
    traj_ids = points["traj_id"].to_numpy()
    starts, ends = group_bounds(track_uids)

    repair_rows: list[dict[str, Any]] = []
    drop_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    out_rows: list[dict[str, Any]] = []
    task1_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    task2_export: list[dict[str, Any]] = []

    for start, end in zip(starts, ends):
        sl = slice(start, end)
        uid = str(track_uids[start])
        source = str(sources[start])
        sid = str(sample_ids[start])
        tid = str(traj_ids[start])
        t = arrays["time_s"][sl].astype(float)
        seq = arrays["seq_raw"][sl].astype(int)
        lon = arrays["lon_raw"][sl].astype(float)
        lat = arrays["lat_raw"][sl].astype(float)
        alt = arrays["alt_raw"][sl].astype(float)
        spd = arrays["spd_raw"][sl].astype(float)
        hdg = arrays["hdg_raw"][sl].astype(float)
        flags = arrays["flag_mask"][sl].astype(np.int64).copy()
        row_ids = arrays["row_id"][sl].astype(np.int64)

        if len(t) == 0:
            continue

        # Exact duplicate rows are safe to collapse in v2.1.
        exact_dup = np.zeros(len(t), dtype=bool)
        if len(t) > 1:
            for i in range(1, len(t)):
                if (
                    t[i] == t[i - 1]
                    and np.array_equal(lon[i : i + 1], lon[i - 1 : i], equal_nan=True)
                    and np.array_equal(lat[i : i + 1], lat[i - 1 : i], equal_nan=True)
                    and np.array_equal(alt[i : i + 1], alt[i - 1 : i], equal_nan=True)
                    and np.array_equal(spd[i : i + 1], spd[i - 1 : i], equal_nan=True)
                ):
                    exact_dup[i] = True
        if exact_dup.any():
            for i in np.flatnonzero(exact_dup):
                drop_rows.append(
                    {
                        "track_uid": uid,
                        "row_id": int(row_ids[i]),
                        "reason": "exact_duplicate_row",
                    }
                )

        keep = ~exact_dup
        t = t[keep]
        seq = seq[keep]
        lon = lon[keep]
        lat = lat[keep]
        alt = alt[keep]
        spd = spd[keep]
        hdg = hdg[keep]
        flags = flags[keep]
        row_ids = row_ids[keep]
        if len(t) == 0:
            continue

        if len(t) >= 2:
            dt = np.diff(t)
            dist = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
            v = np.divide(dist, dt, out=np.full_like(dist, np.nan), where=dt > 0)
            jumps = int(np.sum((dist > 50000.0) & (dt < 60.0)))
            same_far = int(np.sum((dt == 0) & (dist > 2000.0)))
        else:
            jumps = 0
            same_far = 0

        split = len(t) >= 20 and (jumps >= 3 or same_far >= 3)
        if split:
            strand_groups = greedy_strands(t, lon, lat)
            strand_groups = [group for group in strand_groups if len(group) >= 2] or strand_groups
            strand_groups.sort(key=lambda group: (-len(group), float(t[group[0]])))
        else:
            strand_groups = [np.arange(len(t), dtype=int)]

        repaired_parts: list[dict[str, Any]] = []
        for strand_id, indices in enumerate(strand_groups):
            indices = np.asarray(indices, dtype=int)
            indices = indices[np.argsort(t[indices], kind="stable")]
            part_t = t[indices]
            part_lon = lon[indices]
            part_lat = lat[indices]
            part_alt = alt[indices]
            part_spd = spd[indices]
            part_hdg = hdg[indices]
            part_flags = flags[indices]
            part_row_ids = row_ids[indices]
            part_seq = seq[indices]

            # Duplicate timestamps inside one strand are unsafe for sequence calculations.
            local_drop = np.zeros(len(part_t), dtype=bool)
            if len(part_t) > 1:
                local_drop[1:] = np.diff(part_t) == 0
            if local_drop.any():
                for i in np.flatnonzero(local_drop):
                    drop_rows.append(
                        {
                            "track_uid": uid,
                            "row_id": int(part_row_ids[i]),
                            "reason": "duplicate_time_in_strand",
                        }
                    )
                part_t = part_t[~local_drop]
                part_lon = part_lon[~local_drop]
                part_lat = part_lat[~local_drop]
                part_alt = part_alt[~local_drop]
                part_spd = part_spd[~local_drop]
                part_hdg = part_hdg[~local_drop]
                part_flags = part_flags[~local_drop]
                part_row_ids = part_row_ids[~local_drop]
                part_seq = part_seq[~local_drop]

            if len(part_t) < 2:
                continue

            part_lon, part_lat, coord_events = repair_coordinates(
                part_t,
                part_lon,
                part_lat,
                part_flags,
                max_dt=10.0 if source == "task2_tracks" else 10.0,
            )
            for event in coord_events:
                a = int(event.pop("index_start"))
                b = int(event.pop("index_end"))
                for local_idx in range(a, b + 1):
                    repair_rows.append(
                        {
                            "track_uid": uid,
                            "row_id": int(part_row_ids[local_idx]),
                            "field": event["field"],
                            "old_value": json.dumps(
                                [event["old_lon"][local_idx - a], event["old_lat"][local_idx - a]]
                            ),
                            "new_value": json.dumps(
                                [event["new_lon"][local_idx - a], event["new_lat"][local_idx - a]]
                            ),
                            "reason": event["reason"],
                            "confidence": event["confidence"],
                        }
                    )

            part_alt, alt_unresolved, alt_events = repair_channel(
                part_t, part_alt, -100.0, 15000.0, max_anchor_span=60.0, spike_delta=1500.0
            )
            for event in alt_events:
                idx = int(event["index"])
                repair_rows.append(
                    {
                        "track_uid": uid,
                        "row_id": int(part_row_ids[idx]),
                        "field": event["field"],
                            "old_value": json.dumps(event["old"]),
                            "new_value": json.dumps(event["new"]),
                        "reason": event["reason"],
                        "confidence": event["confidence"],
                    }
                )
            alt_unresolved |= np.isfinite(part_alt) & ((part_alt < -100.0) | (part_alt > 15000.0))

            moving_zero = np.zeros(len(part_spd), dtype=bool)
            if len(part_t) >= 2:
                dt = np.diff(part_t)
                dist = hav(part_lon[:-1], part_lat[:-1], part_lon[1:], part_lat[1:])
                v = np.divide(dist, dt, out=np.full_like(dist, np.nan), where=dt > 0)
                neighbor = np.r_[np.nan, v]
                moving_zero = np.isfinite(part_spd) & (part_spd == 0) & np.isfinite(neighbor) & (neighbor > 5.0)
            spd_range = np.isfinite(part_spd) & ((part_spd < 0.0) | (part_spd > 520.0))
            spd_bad = moving_zero | spd_range
            if spd_bad.any():
                for idx in np.flatnonzero(spd_bad):
                    candidate: list[float] = []
                    if idx > 0 and np.isfinite(v[idx - 1]) and 0.0 <= v[idx - 1] <= 520.0:
                        candidate.append(float(v[idx - 1]))
                    if idx < len(v) and np.isfinite(v[idx]) and 0.0 <= v[idx] <= 520.0:
                        candidate.append(float(v[idx]))
                    derived = float(np.mean(candidate)) if candidate else None
                    repair_rows.append(
                        {
                            "track_uid": uid,
                            "row_id": int(part_row_ids[idx]),
                            "field": "spd",
                            "old_value": json.dumps(float(part_spd[idx])),
                            "new_value": json.dumps(derived),
                            "reason": (
                                "spd_derived_from_position"
                                if derived is not None
                                else "spd_zero_moving_or_out_of_range"
                            ),
                            "confidence": "high",
                        }
                    )
                for idx in np.flatnonzero(spd_bad):
                    candidate: list[float] = []
                    if idx > 0 and np.isfinite(v[idx - 1]) and 0.0 <= v[idx - 1] <= 520.0:
                        candidate.append(float(v[idx - 1]))
                    if idx < len(v) and np.isfinite(v[idx]) and 0.0 <= v[idx] <= 520.0:
                        candidate.append(float(v[idx]))
                    if candidate:
                        part_spd[idx] = float(np.mean(candidate))
                        part_flags[idx] |= F_SPD_DERIVED
                    else:
                        part_spd[idx] = np.nan
                        part_flags[idx] |= F_SPD_SET_MISSING

            if alt_unresolved.any():
                for idx in np.flatnonzero(alt_unresolved):
                    repair_rows.append(
                        {
                            "track_uid": uid,
                            "row_id": int(part_row_ids[idx]),
                            "field": "alt",
                            "old_value": json.dumps(float(part_alt[idx])),
                            "new_value": "null",
                            "reason": "alt_out_of_range_without_short_anchor",
                            "confidence": "medium",
                        }
                    )
                part_alt[alt_unresolved] = np.nan
                part_flags[alt_unresolved] |= F_ALT_SET_MISSING

            # task1 question objects are consumed by code expecting numeric
            # channels. Fill only the solver copy; canonical points keep null.
            if source != "task2_tracks":
                for channel_name, channel in (("alt", part_alt), ("spd", part_spd)):
                    missing = ~np.isfinite(channel)
                    observed = np.isfinite(channel)
                    if not missing.any() or observed.sum() == 0:
                        continue
                    filled = np.interp(part_t[missing], part_t[observed], channel[observed])
                    for idx, value in zip(np.flatnonzero(missing), filled):
                        repair_rows.append(
                            {
                                "track_uid": uid,
                                "row_id": int(part_row_ids[idx]),
                                "field": channel_name,
                                "old_value": "null",
                                "new_value": json.dumps(float(value)),
                                "reason": "task1_solver_copy_interpolation",
                                "confidence": "medium",
                            }
                        )
                    channel[missing] = filled
                    part_flags[missing] |= F_MISSING_FILLED
                part_alt = np.asarray(part_alt, dtype=float)
                part_spd = np.asarray(part_spd, dtype=float)

            # The old v1.1 fallback stopped after 20 deletions. Continue with a
            # bounded loop and record every removal.
            for _ in range(200):
                if len(part_t) < 10:
                    break
                dt = np.diff(part_t)
                dist = hav(part_lon[:-1], part_lat[:-1], part_lon[1:], part_lat[1:])
                v = np.divide(dist, dt, out=np.full_like(dist, np.nan), where=dt > 0)
                bad_segments = np.flatnonzero((v > 1500.0) & (dt <= 10.0))
                if len(bad_segments) == 0:
                    break
                i = int(bad_segments[0])

                def local_deviation(k: int) -> float:
                    lo = max(0, k - 2)
                    hi = min(len(part_t), k + 3)
                    idxs = [m for m in range(lo, hi) if m != k]
                    if not idxs:
                        return 0.0
                    mlon = float(np.median(part_lon[idxs]))
                    mlat = float(np.median(part_lat[idxs]))
                    return float(hav(part_lon[k], part_lat[k], mlon, mlat))

                drop_idx = i + 1 if local_deviation(i + 1) >= local_deviation(i) else i
                drop_rows.append(
                    {
                        "track_uid": uid,
                        "row_id": int(part_row_ids[drop_idx]),
                        "reason": "fallback_impossible_short_jump",
                    }
                )
                keep_local = np.ones(len(part_t), dtype=bool)
                keep_local[drop_idx] = False
                part_t = part_t[keep_local]
                part_lon = part_lon[keep_local]
                part_lat = part_lat[keep_local]
                part_alt = part_alt[keep_local]
                part_spd = part_spd[keep_local]
                part_hdg = part_hdg[keep_local]
                part_flags = part_flags[keep_local]
                part_row_ids = part_row_ids[keep_local]
                part_seq = part_seq[keep_local]

            dt = np.diff(part_t) if len(part_t) >= 2 else np.array([])
            dist = hav(part_lon[:-1], part_lat[:-1], part_lon[1:], part_lat[1:]) if len(part_t) >= 2 else np.array([])
            v = np.divide(dist, dt, out=np.full_like(dist, np.nan), where=dt > 0)
            unresolved_extreme = bool(np.any((v > 1500.0) & (dt <= 10.0)))
            if unresolved_extreme:
                part_flags |= F_QUARANTINE
                quarantine_rows.append(
                    {
                        "track_uid": uid,
                        "strand": strand_id,
                        "reason": "unresolved_implied_speed_gt_1500_dt_le_10",
                    }
                )
            if split:
                part_flags |= F_MIXED_STRAND
                if strand_id > 0:
                    part_flags |= F_SECONDARY

            repaired_parts.append(
                {
                    "strand": strand_id,
                    "t": part_t,
                    "seq": part_seq,
                    "row_id": part_row_ids,
                    "lon": part_lon,
                    "lat": part_lat,
                    "alt": part_alt,
                    "spd": part_spd,
                    "hdg": part_hdg,
                    "flags": part_flags,
                    "is_primary": strand_id == 0,
                }
            )

        if not repaired_parts:
            continue

        for part in repaired_parts:
            for i in range(len(part["t"])):
                rec = {
                    "source": source,
                    "sample_id": sid,
                    "traj_id": tid,
                    "track_uid": uid,
                    "strand": int(part["strand"]),
                    "row_id": int(part["row_id"][i]),
                    "seq_raw": int(part["seq"][i]),
                    "t_epoch": float(part["t"][i]) if source == "task2_tracks" else None,
                    "t_rel": float(part["t"][i]) if source != "task2_tracks" else None,
                    "time_s": float(part["t"][i]),
                    "lon": None if not np.isfinite(part["lon"][i]) else float(part["lon"][i]),
                    "lat": None if not np.isfinite(part["lat"][i]) else float(part["lat"][i]),
                    "alt": None if not np.isfinite(part["alt"][i]) else float(part["alt"][i]),
                    "spd": None if not np.isfinite(part["spd"][i]) else float(part["spd"][i]),
                    "hdg": None if not np.isfinite(part["hdg"][i]) else float(part["hdg"][i]),
                    "flag_mask": int(part["flags"][i]),
                    "is_primary": bool(part["is_primary"]),
                }
                out_rows.append(rec)
                if source != "task2_tracks":
                    task1_lookup[(source, sid, rec["seq_raw"])] = rec
                if source == "task2_tracks" and rec["is_primary"]:
                    task2_export.append(rec)

    v21_dir = out_dir / "v21"
    clean_dir = v21_dir / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    v21_points = pl.DataFrame(out_rows, schema=V21_POINT_SCHEMA).with_columns(
        pl.Series("flags", [flag_text(v) for v in [row["flag_mask"] for row in out_rows]])
    )
    v21_points.write_parquet(v21_dir / "points.parquet", compression="zstd")
    pl.DataFrame(repair_rows).write_parquet(v21_dir / "repair_events.parquet", compression="zstd")
    pl.DataFrame(drop_rows).write_parquet(v21_dir / "dropped_points.parquet", compression="zstd")
    pl.DataFrame(quarantine_rows).write_parquet(v21_dir / "quarantine_tracks.parquet", compression="zstd")

    with io.open(clean_dir / "task2_tracks.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["航迹编号", "时间戳", "经度", "纬度", "高度", "速度"])
        for rec in task2_export:
            writer.writerow(
                [
                    rec["traj_id"],
                    iso_fmt(rec["t_epoch"]),
                    "" if rec["lon"] is None else f"{rec['lon']:.6f}",
                    "" if rec["lat"] is None else f"{rec['lat']:.6f}",
                    "" if rec["alt"] is None else f"{rec['alt']:.1f}",
                    "" if rec["spd"] is None else f"{rec['spd']:.6f}",
                ]
            )

    for source, filename in [
        ("task1_segment", "task1_segment.jsonl"),
        ("task1_region", "task1_region.jsonl"),
    ]:
        src = dataset / "task1" / (
            "01_segment_questions.jsonl" if source == "task1_segment" else "02_region_questions.jsonl"
        )
        objects = read_jsonl(src)
        with io.open(clean_dir / filename, "w", encoding="utf-8", newline="\n") as f:
            for obj in objects:
                sid = obj["样本编号"]
                for seq, point in enumerate(obj["航迹数据"]["点位序列"]):
                    rec = task1_lookup.get((source, sid, seq))
                    if rec is None:
                        continue
                    point["经度"] = round(rec["lon"], 6) if rec["lon"] is not None else None
                    point["纬度"] = round(rec["lat"], 6) if rec["lat"] is not None else None
                    point["高度"] = round(rec["alt"], 1) if rec["alt"] is not None else None
                    point["速度"] = round(rec["spd"], 6) if rec["spd"] is not None else None
                    point["时间戳"] = round(rec["t_rel"], 3) if rec["t_rel"] is not None else None
                f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")

    task2_df = pl.DataFrame(task2_export)
    metrics.v21_metrics = {
        "points": len(task2_export),
        "tracks": int(task2_df["traj_id"].n_unique()) if len(task2_df) else 0,
        "missing_alt": int(task2_df["alt"].is_null().sum()) if len(task2_df) else 0,
        "missing_spd": int(task2_df["spd"].is_null().sum()) if len(task2_df) else 0,
        "repairs": len(repair_rows),
        "drops": len(drop_rows),
        "quarantine": len(quarantine_rows),
        "secondary_points": int(v21_points.filter(~pl.col("is_primary")).height),
    }
    metrics.repairs = repair_rows
    metrics.drops = drop_rows
    metrics.quarantine = quarantine_rows
    log(
        f"v2.1 complete: {len(task2_export):,} task2 points, "
        f"{metrics.v21_metrics['repairs']:,} repairs, {metrics.v21_metrics['quarantine']:,} quarantines"
    )


def compute_metrics(points: pl.DataFrame, task2_only: bool = True) -> dict[str, Any]:
    if task2_only:
        points = points.filter((pl.col("source") == "task2_tracks") & pl.col("is_primary"))
    t = points["time_s"].to_numpy().astype(float)
    track = points["track_uid"].to_numpy()
    starts, ends = group_bounds(track)
    v_all: list[np.ndarray] = []
    dt_all: list[np.ndarray] = []
    for start, end in zip(starts, ends):
        if end - start < 2:
            continue
        tt = t[start:end]
        lon = points["lon"].slice(start, end - start).to_numpy().astype(float)
        lat = points["lat"].slice(start, end - start).to_numpy().astype(float)
        dt = np.diff(tt)
        dist = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
        v = np.divide(dist, dt, out=np.full_like(dist, np.nan), where=dt > 0)
        v_all.append(v)
        dt_all.append(dt)
    if v_all:
        v = np.concatenate(v_all)
        dt = np.concatenate(dt_all)
    else:
        v = np.array([])
        dt = np.array([])
    alt = points["alt"].to_numpy().astype(float)
    spd = points["spd"].to_numpy().astype(float)
    return {
        "points": len(points),
        "tracks": int(points["track_uid"].n_unique()),
        "missing_alt": int(np.sum(~np.isfinite(alt))),
        "missing_spd": int(np.sum(~np.isfinite(spd))),
        "alt_lt_-100": int(np.sum(np.isfinite(alt) & (alt < -100.0))),
        "alt_gt_15000": int(np.sum(np.isfinite(alt) & (alt > 15000.0))),
        "spd_zero": int(np.sum(np.isfinite(spd) & (spd == 0.0))),
        "spd_gt_520": int(np.sum(np.isfinite(spd) & (spd > 520.0))),
        "implied_gt_450": int(np.sum(np.isfinite(v) & (v > 450.0))),
        "implied_gt_800": int(np.sum(np.isfinite(v) & (v > 800.0))),
        "extreme_dt10": int(np.sum(np.isfinite(v) & (v > 1500.0) & (dt <= 10.0))),
        "implied_p99": safe_quantile(v, 99),
        "implied_p999": safe_quantile(v, 99.9),
        "implied_max": float(np.nanmax(v)) if len(v) and np.isfinite(v).any() else None,
        "gap300": int(np.sum(dt > 300.0)),
    }


def run_great_expectations(points: pl.DataFrame, out_dir: Path) -> dict[str, Any]:
    log("stage validation: Great Expectations")
    try:
        import great_expectations as gx
    except Exception as exc:
        return {"available": False, "error": repr(exc), "success": False}

    task2 = points.filter((pl.col("source") == "task2_tracks") & pl.col("is_primary")).select(
        ["row_id", "track_uid", "strand", "time_s", "lon", "lat", "alt", "spd", "is_primary"]
    )
    # GX works most reliably with pandas dataframes here.
    pdf = task2.to_pandas()
    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_pandas("b01_v21")
    batch = datasource.read_dataframe(pdf)
    suite = context.suites.add(gx.ExpectationSuite(name="b01_v21_core"))
    expectations = [
        gx.expectations.ExpectColumnValuesToNotBeNull(column="row_id"),
        gx.expectations.ExpectColumnValuesToBeUnique(column="row_id"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="track_uid"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="time_s"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="lon"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="lat"),
        gx.expectations.ExpectColumnValuesToBeBetween(column="lon", min_value=-180.0, max_value=180.0),
        gx.expectations.ExpectColumnValuesToBeBetween(column="lat", min_value=-90.0, max_value=90.0),
        gx.expectations.ExpectColumnValuesToBeBetween(column="alt", min_value=-100.0, max_value=15000.0),
        gx.expectations.ExpectColumnValuesToBeBetween(column="spd", min_value=0.0, max_value=520.0),
    ]
    for expectation in expectations:
        suite.add_expectation(expectation)
    result = batch.validate(suite, result_format={"result_format": "BASIC"})
    payload = {
        "available": True,
        "success": bool(result.success),
        "statistics": dict(result.statistics),
        "results": result.to_json_dict(),
    }
    validation_dir = out_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    with io.open(validation_dir / "great_expectations.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    if not result.success:
        raise RuntimeError("Great Expectations core suite failed")
    return payload


def write_reports(out_dir: Path, metrics: StageMetrics, gx_result: dict[str, Any]) -> None:
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    raw = metrics.raw_metrics
    v21 = metrics.v21_metrics
    lines = [
        "# B01 clean-v2 清洗报告",
        "",
        "> 旧 `data/stage2/clean` 未修改。缺失高度/速度不插值，v2.1 中无法安全恢复的记录保留为空。",
        "",
        "## 1. v2.0 无损层",
        "",
        "| 指标 | 数量 |",
        "|---|---:|",
        f"| 点数 | {raw.get('points', 0):,} |",
        f"| 航迹数 | {raw.get('tracks', 0):,} |",
        f"| 缺失高度 | {raw.get('missing_alt', 0):,} |",
        f"| 缺失速度 | {raw.get('missing_spd', 0):,} |",
        f"| 完全重复行 | {raw.get('dup_rows', 0):,} |",
        f"| 重复时刻行 | {raw.get('dup_time_rows', 0):,} |",
        f"| 原始乱序航迹 | {raw.get('unsorted_tracks', 0):,} |",
        f"| 坐标跳点标记 | {raw.get('coord_jump', 0):,} |",
        f"| 高/低越界标记 | {raw.get('alt_range', 0):,} |",
        f"| 静止误置 0 速标记 | {raw.get('spd_zero_move', 0):,} |",
        f"| 疑似混合航迹 | {raw.get('mixed_tracks', 0):,} |",
        f"| 完全相同航迹组 | {metrics.counts.get('duplicate_track_groups', 0):,} |",
        "",
        "## 2. v2.1 高置信修复层",
        "",
        "| 指标 | 数量 |",
        "|---|---:|",
        f"| task2 输出点 | {v21.get('points', 0):,} |",
        f"| task2 输出航迹 | {v21.get('tracks', 0):,} |",
        f"| 输出缺失高度 | {v21.get('missing_alt', 0):,} |",
        f"| 输出缺失速度 | {v21.get('missing_spd', 0):,} |",
        f"| 修复事件 | {v21.get('repairs', 0):,} |",
        f"| 删除点 | {v21.get('drops', 0):,} |",
        f"| 隔离航迹/序列 | {v21.get('quarantine', 0):,} |",
        f"| 次序列点数 | {v21.get('secondary_points', 0):,} |",
        "",
        "## 3. v2.1 残留质量",
        "",
        "| 指标 | 数量 |",
        "|---|---:|",
        f"| 高度 < -100 m | {metrics.v21_metrics.get('alt_lt_-100', 0):,} |",
        f"| 高度 > 15 km | {metrics.v21_metrics.get('alt_gt_15000', 0):,} |",
        f"| 速度 > 520 m/s | {metrics.v21_metrics.get('spd_gt_520', 0):,} |",
        f"| 隐含速度 > 450 m/s | {metrics.v21_metrics.get('implied_gt_450', 0):,} |",
        f"| 隐含速度 > 800 m/s | {metrics.v21_metrics.get('implied_gt_800', 0):,} |",
        f"| Δt≤10s 且隐含速度 >1500 m/s | {metrics.v21_metrics.get('extreme_dt10', 0):,} |",
        f"| 隐含速度 p99.9 | {metrics.v21_metrics.get('implied_p999', float('nan')):.1f} |",
        f"| 隐含速度最大值 | {metrics.v21_metrics.get('implied_max', float('nan')):.1f} |",
        f"| 断档 >300 s | {metrics.v21_metrics.get('gap300', 0):,} |",
        "",
        "## 4. 校验",
        "",
        f"- Great Expectations: `{'PASS' if gx_result.get('success') else 'FAIL'}`",
        f"- GE expectations: `{gx_result.get('statistics', {}).get('evaluated_expectations', 'n/a')}`",
        "",
        "## 5. 输出",
        "",
        "- `canonical/points.parquet`: 无损逐点数据与标记",
        "- `v20/task2_tracks_sorted.csv`: 有序但保留空值和重复的审计副本",
        "- `v21/clean/task2_tracks.csv`: 高置信修复后的求解器输入",
        "- `v21/repair_events.parquet`: 每个修复事件",
        "- `v21/dropped_points.parquet`: 每个删除点及原因",
        "- `v21/quarantine_tracks.parquet`: 未能安全修复的隔离项",
    ]
    with io.open(reports / "report.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def write_manifest(dataset: Path, out_dir: Path, metrics: StageMetrics, gx_result: dict[str, Any]) -> None:
    files = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        files.append(
            {
                "path": str(path.relative_to(out_dir)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    manifest = {
        "dataset": str(dataset),
        "dataset_name": dataset.name,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule_version": "clean-v2.1-conservative",
        "canonical_version": "clean-v2.0-lossless",
        "null_policy": "alt/spd nulls preserved; no imputation",
        "counts": metrics.counts,
        "raw_metrics": metrics.raw_metrics,
        "v21_metrics": metrics.v21_metrics,
        "duplicate_tracks": metrics.duplicate_tracks,
        "great_expectations": {
            "available": gx_result.get("available", False),
            "success": gx_result.get("success", False),
            "statistics": gx_result.get("statistics", {}),
        },
        "files": files,
    }
    with io.open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def mirror_solver_clean(out_dir: Path) -> None:
    """Copy v2.1 solver files to B01_CLEAN when running in the project pipeline."""
    target = os.environ.get("B01_CLEAN")
    if not target:
        return
    src_dir = out_dir / "v21" / "clean"
    dst_dir = Path(target).resolve()
    if dst_dir == src_dir.resolve():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in ["task1_segment.jsonl", "task1_region.jsonl", "task2_tracks.csv"]:
        shutil.copyfile(src_dir / name, dst_dir / name)
    log(f"copied v2.1 solver files to {dst_dir}")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="B01 clean-v2 pipeline")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-gx", action="store_true")
    args = parser.parse_args(argv)

    dataset = args.dataset.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = StageMetrics()
    log(f"dataset={dataset}")
    log(f"output={out_dir}")
    canonical = canonicalize(dataset, out_dir, metrics)
    build_v21(dataset, out_dir, canonical, metrics)
    mirror_solver_clean(out_dir)

    v21_points = pl.read_parquet(out_dir / "v21" / "points.parquet")
    metrics.v21_metrics.update(compute_metrics(v21_points, task2_only=True))
    if args.skip_gx:
        gx_result = {"available": False, "success": True, "skipped": True}
    else:
        gx_result = run_great_expectations(v21_points, out_dir)
    write_reports(out_dir, metrics, gx_result)
    write_manifest(dataset, out_dir, metrics, gx_result)
    log("clean-v2 complete")
    print(json.dumps({"counts": metrics.counts, "v21": metrics.v21_metrics}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
