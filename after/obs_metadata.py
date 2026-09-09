"""Write observation metadata from explicit scan records and current cut H5 files."""

from pathlib import Path

import h5py

from .provenance import write_json_atomic

CUT_FIELDS = (
    "start_sample", "file_mjd", "toa_sec", "time_reso", "npol", "nchan",
    "segment_length", "obs_start_mjd", "beam", "dm", "cut_signature",
)
OBSERVATION_FIELDS = (
    "beam", "obs_start_mjd", "obs_duration_sec", "obs_duration_method",
    "raw_data_host", "raw_data_path", "raw_first_file", "raw_last_file",
    "raw_file_count", "raw_time_reso", "raw_first_file_nsamp",
    "raw_last_file_nsamp", "raw_data_quality",
)


def observation_record(info, beam):
    """Describe one selected raw scan using its FITS headers."""
    return {
        "beam": int(beam),
        "obs_start_mjd": float(info["start_mjd"]),
        "obs_duration_sec": float(info["obs_duration_sec"]),
        "obs_duration_method": info["obs_duration_method"],
        "raw_data_host": info["raw_data_host"],
        "raw_data_path": info["raw_data_path"],
        "raw_first_file": info["raw_first_file"],
        "raw_last_file": info["raw_last_file"],
        "raw_file_count": int(info["raw_file_count"]),
        "raw_time_reso": float(info["time_reso"]),
        "raw_first_file_nsamp": int(info["file_nsamp"]),
        "raw_last_file_nsamp": int(info["last_file_nsamp"]),
        "raw_data_quality": {},
    }


def observation_duration(observations):
    """Measure the union of scan intervals, counting simultaneous beams once."""
    origin = min(record["obs_start_mjd"] for record in observations)
    intervals = sorted(
        ((record["obs_start_mjd"] - origin) * 86400,
         (record["obs_start_mjd"] - origin) * 86400 + record["obs_duration_sec"])
        for record in observations
    )
    total = 0.0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def build_obs_info(h5_files, observations, source_name, observation_date):
    """Build one complete summary; scan records are supplied by the caller."""
    scans = []
    for record in observations:
        scan = {field: record[field] for field in OBSERVATION_FIELDS}
        if scan not in scans:
            scans.append(scan)
    scans.sort(key=lambda record: (
        record["obs_start_mjd"], record["beam"], record["raw_data_path"],
        record["raw_first_file"],
    ))
    if not scans:
        raise ValueError("Observation records are required")

    records = []
    for path in sorted(Path(path) for path in h5_files):
        with h5py.File(path, "r") as handle:
            records.append((path.name, float(handle.attrs["obs_start_mjd"]),
                            float(handle.attrs["toa_sec"])))
    if not records:
        raise ValueError("Cut H5 files are required")
    origin = min(record[1] for record in records)
    return {
        "source_name": source_name,
        "observation_date": observation_date,
        "obs_start_mjd": origin,
        "obs_duration_sec": observation_duration(scans),
        "observations": scans,
        "bursts": [
            {"file": name, "toa_sec": toa + (start - origin) * 86400}
            for name, start, toa in records
        ],
    }


def write_obs_info_json(output_dir, observations, source_name, observation_date):
    """Write a fresh summary from current inputs."""
    output_path = Path(output_dir)
    h5_files = sorted(
        path for path in output_path.glob("*.h5")
        if not path.name.endswith("_cal.h5")
    )
    result = build_obs_info(h5_files, observations, source_name, observation_date)
    path = output_path / "obs_info.json"
    write_json_atomic(path, result)
    return path
