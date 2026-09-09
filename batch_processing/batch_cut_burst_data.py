# fmt: off

"""Run :mod:`after.cut_burst_data` on a Burst.txt table and write date-grouped H5 cuts."""

from __future__ import annotations

import argparse
import bz2
import gzip
import lzma
import math
import os
import re
import shutil
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

SCRIPT_DIR  = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from after.cut_burst_data import (  # noqa: E402  # 先把仓库根目录加入 sys.path
    calc_dispersion_shift,
    cut_one_burst,
    read_obs_info,
    observation_record,
    save_obs_json,
)

DEFAULT_SEGMENT_LENGTH = 4096 * 16
OPTIONAL_COLUMNS = {
    "segment_length": int,
    "output_date": str,
    "raw_prefix": str,
    "raw_first_index": int,
    "raw_last_index": int,
    "start_sample": int,
    "raw_start_mjd": float,
    "output_start_mjd": float,
    "raw_access": str,
}


def read_burst_txt(path: Path):
    """Read seven-column catalogs and named per-observation cut settings."""
    rows = []
    header = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if parts[0].lower() == "base":
                header = [name.lower() for name in parts]
                continue
            if len(parts) < 7:
                raise ValueError(f"Malformed row {path}:{line_no}: {line.rstrip()}")
            base, project, name, date, beam, dm, toa = parts[:7]
            row = {
                    "base": base,
                    "project": project,
                    "name": name,
                    "date": date,
                    "beam": int(beam),
                    "dm": float(dm),
                    "time": float(toa),
            }
            for column, value in zip(header[7:], parts[7:]):
                if column in OPTIONAL_COLUMNS and value != "-":
                    row[column] = OPTIONAL_COLUMNS[column](value)
            if header and len(parts) < len(header):
                raise ValueError(f"Missing catalog columns at {path}:{line_no}")
            if not 1 <= row["beam"] <= 19:
                raise ValueError(f"Invalid beam at {path}:{line_no}")
            for key in ("dm", "time"):
                if not math.isfinite(row[key]) or row[key] < 0:
                    raise ValueError(f"Invalid {key} at {path}:{line_no}")
            if row.get("segment_length", 1) <= 0:
                raise ValueError(f"Invalid segment_length at {path}:{line_no}")
            for key in ("date", "output_date"):
                if key in row and not re.fullmatch(r"\d{8}(?:_\d+)?", row[key]):
                    raise ValueError(f"Invalid {key} at {path}:{line_no}")
            prefix = row.get("raw_prefix", "")
            if "/" in prefix or "\\" in prefix:
                raise ValueError(f"raw_prefix must be a filename prefix at {path}:{line_no}")
            first = row.get("raw_first_index", 1)
            if first < 1 or row.get("raw_last_index", first) < first:
                raise ValueError(f"Invalid raw file index range at {path}:{line_no}")
            for key in ("raw_start_mjd", "output_start_mjd"):
                if key in row and not math.isfinite(row[key]):
                    raise ValueError(f"Invalid {key} at {path}:{line_no}")
            rows.append(row)
    return rows


def find_file_list(data_path: Path, beam: int, raw_prefix=None, first_index=1, last_index=None):
    """Select a scan and prefer a plain FITS when a compressed copy also exists."""
    beam_pattern = re.compile(rf"(?:^|[-_])M{beam:02d}(?=[-_.]|$)")
    selected = {}
    for name in os.listdir(data_path):
        match = re.fullmatch(r"(.+)_(\d+)\.fits(?:\.(xz|gz|bz2))?", name)
        if match is None or not beam_pattern.search(name):
            continue
        if "_cal" in name.lower() or any(x in name for x in ("_F_", "_N_", "_W_")):
            continue
        if raw_prefix and match[1] != raw_prefix:
            continue
        index = int(match[2])
        if index < first_index or (last_index is not None and index > last_index):
            continue
        logical_name = name if match[3] is None else name[: -(len(match[3]) + 1)]
        previous = selected.get(logical_name)
        if previous is None or name == logical_name:
            selected[logical_name] = name
    files = [selected[key] for key in sorted(
        selected, key=lambda name: (re.match(r"(.+)_(\d+)\.fits$", name)[1],
                                    int(re.match(r"(.+)_(\d+)\.fits$", name)[2]))
    )]
    if raw_prefix:
        indices = [int(re.search(r"_(\d+)\.fits", name)[1]) for name in files]
        end = last_index if last_index is not None else max(indices, default=first_index - 1)
        expected = list(range(first_index, end + 1))
        if indices != expected:
            missing = sorted(set(expected) - set(indices))
            raise ValueError(f"Incomplete raw scan {data_path}/{raw_prefix}: missing indices {missing}")
    return files


def copy_calibration_fits(source: Path, destination_dir: Path, overwrite=False):
    """Write a plain calibration FITS, streaming any supported compression."""
    openers = {".xz": lzma.open, ".gz": gzip.open, ".bz2": bz2.open}
    opener = openers.get(source.suffix, open)
    name = source.stem if source.suffix in openers else source.name
    destination = destination_dir / name
    if destination.exists() and not overwrite:
        return destination
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with opener(source, "rb") as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def group_burst_rows(rows, default_segment_length):
    """Keep each raw scan, output directory and cut length in its own group."""
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("base", "project", "name", "date", "beam", "dm")) + (
            row.get("segment_length", default_segment_length),
            row.get("output_date", row["date"]),
            row.get("raw_prefix", ""),
            row.get("raw_first_index", 1),
            row.get("raw_last_index", 0),
            row.get("raw_start_mjd", 0.0),
            row.get("output_start_mjd", 0.0),
        )
        grouped[key].append(row)
    return grouped


def clear_existing_outputs(output_root, save_frb_name, rows):
    """Clear each selected output date and beam once before rebuilding groups."""
    targets = {(row.get("output_date", row["date"]), row["beam"]) for row in rows}
    for date, beam in sorted(targets):
        directory = Path(output_root) / date
        for path in directory.glob(f"{save_frb_name}-{date}-M{beam:02d}-*.h5"):
            path.unlink()
        (directory / "obs_info.json").unlink(missing_ok=True)


def run_group(args, dry_run=False, clear_outputs=True):
    (
        key,
        rows,
        output_root,
        save_frb_name,
        segment_length,
        workers,
        overwrite,
        copy_first_fits,
    ) = args
    base, project, raw_name, date, beam, dm = key
    if len(group_burst_rows(rows, segment_length)) != 1:
        raise ValueError("run_group requires one raw scan, output date and cut length")
    settings = rows[0]
    segment_length = settings.get("segment_length", segment_length)
    output_date = settings.get("output_date", date)
    data_path = Path(f"/{base}/{project}/{raw_name}/{date}/")
    save_path = Path(output_root) / output_date

    if not data_path.exists():
        access = settings.get("raw_access", "the processing account")
        raise FileNotFoundError(f"{data_path}; catalog read access: {access}")

    file_list = find_file_list(
        data_path, beam, settings.get("raw_prefix"),
        settings.get("raw_first_index", 1), settings.get("raw_last_index"),
    )
    if not file_list:
        raise FileNotFoundError(f"No M{beam:02d} FITS under {data_path}")

    cal_files = find_file_list(data_path, beam, settings.get("raw_prefix"), 1, 1)
    if copy_first_fits and not cal_files:
        raise FileNotFoundError(f"No M{beam:02d} calibration _0001.fits under {data_path}")
    if dry_run:
        print(f"  {data_path} prefix={settings.get('raw_prefix', '*')} "
              f"files={len(file_list)} seg={segment_length} -> {save_path}")
        return output_date, len(rows), None

    save_path.mkdir(parents=True, exist_ok=True)
    if copy_first_fits:
        copy_calibration_fits(data_path / cal_files[0], save_path, overwrite=overwrite)

    if overwrite and clear_outputs:
        clear_existing_outputs(output_root, save_frb_name, rows)

    info              = read_obs_info(str(data_path), file_list)
    if "raw_start_mjd" in settings and abs(info["start_mjd"] - settings["raw_start_mjd"]) * 86400 > 1e-3:
        raise ValueError(f"Raw observation start disagrees with the catalog for {data_path}")
    shifts, max_shift = calc_dispersion_shift(dm, info["freq"], info["time_reso"])
    cut_args = [
        (
            str(data_path),
            str(save_path) + "/",
            file_list,
            info,
            dm,
            row["time"],
            shifts,
            max_shift,
            segment_length,
            save_frb_name,
            output_date,
            beam,
            row.get("start_sample"),
            row.get("output_start_mjd"),
        )
        for row in rows
    ]

    if workers > 1 and len(cut_args) > 1:
        with Pool(workers) as pool:
            pool.starmap(cut_one_burst, cut_args)
    else:
        for cut_arg in cut_args:
            cut_one_burst(*cut_arg)

    return output_date, len(rows), observation_record(info, beam)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burst-txt", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--save-frb-name", default=None)
    parser.add_argument("--segment-length", type=int, default=DEFAULT_SEGMENT_LENGTH)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate catalog groups and raw file lists without writing outputs")
    parser.add_argument(
        "--no-copy-first-fits",
        action = "store_true",
        help   = (
            "Do not copy the first science FITS into each output directory. "
            "Use this when calibration is supplied from the original raw tree."
        ),
    )
    return parser.parse_args()


def main():
    args          = parse_args()
    burst_txt     = Path(args.burst_txt)
    save_frb_name = args.save_frb_name or burst_txt.name[: -len("_Burst.txt")]
    rows          = read_burst_txt(burst_txt)
    if not rows:
        raise SystemExit(f"No rows in {burst_txt}")

    grouped = group_burst_rows(rows, args.segment_length)

    print(f"Loaded {len(rows)} rows in {len(grouped)} data groups")
    group_args = [
        (
            key[:6],
            group_rows,
            args.output_root,
            save_frb_name,
            key[6],
            args.workers,
            args.overwrite,
            not args.no_copy_first_fits,
        )
        for key, group_rows in sorted(grouped.items(), key=lambda item: item[0])
    ]
    if args.overwrite and not args.dry_run:
        clear_existing_outputs(args.output_root, save_frb_name, rows)
    results = [run_group(group_arg, dry_run=args.dry_run, clear_outputs=False) for group_arg in group_args]
    if not args.dry_run:
        observations = defaultdict(list)
        for date, _, observation in results:
            observations[date].append(observation)
        for date, records in sorted(observations.items()):
            save_obs_json(Path(args.output_root) / date, records, save_frb_name, date)
    print("Cut summary:")
    for date, count, _ in results:
        print(f"  {date}: {count}")


if __name__ == "__main__":
    main()

# fmt: on
