# -*- coding: utf-8 -*-
"""
DICOM dose summation and sparse probabilistic evaluation (SPE).

The SPE workflow follows de Jong et al. (2026), Phys. Med. Biol. 71 095016.
For each course, one systematic setup vector and one range error are sampled
from independent Gaussian distributions and shared by every fraction. An
independent random setup vector is added for each fraction. Continuous setup
errors are mapped to the nearest 3D grid point using Euclidean distance;
range errors are independently mapped to the nearest 1D range grid point.

The selected grid doses are single-fraction RBE-weighted doses converted to Gy.
Course doses are sums over fractions, never sums over the 231 error scenarios.
The RT Dose supplies only the common dose-grid geometry. Each patient folder
has its own fraction count, prescription, VOI settings, and output directory.

ROI masks are reconstructed on the RT Dose grid. Dx and Vx use discrete
volume statistics; shape-based contour interpolation approximates, but does
not reproduce, RayStation's proprietary ROI volume reconstruction. Undefined
metrics are exported as NaN. Configure paths and settings below before run.
"""

import copy
import csv
import hashlib
import math
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import UID
from scipy.ndimage import distance_transform_edt, map_coordinates

# Set for one patient only. All helper functions use these local settings.
PATIENT_SETTINGS = None


# ======================== PROGRESS OUTPUT ==============================
# Long runs must report progress in the terminal while they work. Three details
# make that reliable:
#   1. Line buffering. Without it Python blocks output in 8 KB chunks whenever
#      stdout is a pipe or a redirected file, so a run appears silent for
#      minutes. Reconfiguring keeps every message visible immediately.
#   2. Explicit flush in log(). Belt and braces, and it also works when stdout
#      has been replaced by a stream that does not support reconfigure().
#   3. A mirrored run log. Everything printed is also appended to
#      OUTPUT_ROOT / RUN_LOG_FILENAME, so the progress record survives even if
#      the terminal panel is closed, detached, or its scrollback is cleared.
try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, ValueError):  # Pytest capture, redirected stream, ...
    pass

# Open text stream receiving a plain-text copy of every console line. None
# disables mirroring (for example when functions are imported by another tool).
LOG_STREAM = None


def open_run_log(file_path):
    """Start mirroring console output into file_path (truncated each run)."""
    global LOG_STREAM
    resolve_path(file_path).parent.mkdir(parents=True, exist_ok=True)
    LOG_STREAM = open(resolve_path(file_path), "w", encoding="utf-8")
    return LOG_STREAM


def close_run_log():
    """Flush and release the mirrored run log."""
    global LOG_STREAM
    if LOG_STREAM is not None:
        LOG_STREAM.flush()
        LOG_STREAM.close()
        LOG_STREAM = None


def _write_log_line(message, end="\n"):
    """Append one line to the mirrored run log, if it is open."""
    if LOG_STREAM is not None:
        LOG_STREAM.write(f"{message}{end}")
        LOG_STREAM.flush()


def log(message="", end="\n"):
    """Print one progress line, flush it, and mirror it to the run log."""
    print(message, end=end, flush=True)
    _write_log_line(message, end)


def progress_line(message, final=False):
    """Report progress in place on a terminal, one line per update in a log.

    Redrawing with '\r' keeps a terminal readable during long loops, but the
    carriage returns would corrupt a text log, so the mirror always receives
    plain lines and non-interactive output is a plain line as well. The final
    update ends the in-place terminal line so later output starts cleanly.
    """
    if sys.stdout.isatty():
        # Pad to overwrite the previous, possibly longer, terminal line.
        print(f"\r{' ' * 78}\r{message}", end="\n" if final else "", flush=True)
        _write_log_line(message)
    else:
        log(message)


# ======================== USER CONFIGURATION ===========================
# Patient discovery. Every immediate subfolder is evaluated independently.
# Each patient folder needs its 231 NPY scenario doses. RTSTRUCT/RTDOSE may live
# in that same folder or in another one set via "geometry_folder" below; nested
# CT subfolders are ignored because CT pixels are not used by the SPE workflow.
PATIENT_ROOT = Path("DoseMatrix")
PATIENT_FOLDERS = ["Anonymized_RT260745_27Nov26"]  # None evaluates every subfolder.
OUTPUT_ROOT = Path("output")  # Results are written to OUTPUT_ROOT / patient name.
RTSS_PATH = None  # Usually auto-detect; optionally set per patient below.
RTDOSE_PATH = None  # Usually auto-select a unique EFFECTIVE/PLAN dose.
NPY_VALUE_SCALE = 0.01  # RayStation-exported cGy to Gy.
MASK_SUPERSAMPLING = 8  # In-plane ROI samples per dose-voxel edge.
LIST_STRUCTURES_ONLY = False
# Seconds between progress updates during long loops. Smaller values give
# smoother feedback in an interactive terminal; larger values keep logs short.
PROGRESS_INTERVAL_SECONDS = 5.0

# SPE sampling defaults: continuous Gaussian errors, not grid-node sampling.
# Patient-specific values in PATIENT_OVERRIDES take precedence over these.
RUN_SPE_EVALUATION = True
N_COURSES = 1000
N_FRACTIONS = 30
SIGMA_SYSTEMATIC_SETUP_MM = 0.92
SIGMA_RANDOM_SETUP_MM = 1.00
SIGMA_RANGE_PERCENT = 1.5
SETUP_GRID_ORDER = 5
SETUP_GRID_RADIUS_SIGMAS = 3.0
RANGE_GRID_ORDER = 7
RANGE_GRID_RADIUS_SIGMAS = 3.0
RANDOM_SEED = 7  # Fixed for reproducible course sampling.

# Evaluation VOIs and their metric settings. Use exact RTSTRUCT ROI names.
# Metrics accepts "volume", "dx", "dxxcc", "basic", "homogeneity", "vx",
# "vx_rx", "hi_rx", and "ci". Remove unwanted groups or individual parameters.
# dx: custom relative-volume doses; dxxcc: custom absolute-volume doses;
# basic: Dmean/Dstd/Dmin/Dmax; vx: absolute-dose volumes and percentages;
# vx_rx: prescription-relative volumes; ci: Paddick and RTOG indices.
# Dmin/Dmax are nonzero-voxel extrema, not interpolated sub-cc near-extrema.
#
# STRUCTURE BOOLEAN OPERATIONS (needed for simultaneous integrated boost, SIB).
# "subtract_structures" and "add_structures" list extra ROI names that are
# combined with "structure" on the dose grid. Partial voxel coverage is kept, so
# a voxel covered 50% by both compartments yields zero volume. The effective
# shape is (structure + add_structures) - subtract_structures.
#
# SEGMENTED vs NON-SEGMENTED NESTED TARGETS (AAPM TG-263, section 10).
# When several nested target levels receive different doses, every reported
# metric must declare whether the lower-dose volume INCLUDES (non-segmented) or
# EXCLUDES (segmented) the higher-dose volume. TG-263 makes non-segmented the
# default standard and reserves the "!" suffix for segmented contours. The two
# definitions are not interchangeable per metric:
#   * Coverage  (D98, D95, V100%)  -> insensitive. Measured on this patient the
#     two definitions differ by < 0.2% of the prescription, so the non-segmented
#     default is used, as TG-263 recommends.
#   * Near-max / homogeneity (D2, D0.03cc, V107%, Dmean) -> highly sensitive.
#     Non-segmented values are dominated by the inner boost, so TG-263 notes
#     that such a V107% "would necessarily be high, reflecting the ratio of
#     volumes". The European nasopharynx SIB protocol therefore evaluates
#     homogeneity on the SUBTRACTED volume (PTV54 - PTV66). Segmented shells are
#     used here for exactly that purpose.
# D98 is the ICRU 83 near-minimum (D100% is not recommended); D2 is the ICRU 83
# near-maximum that replaces "maximum dose".
#
# FAILURE PROBABILITY. "failure_thresholds_percent_rx" maps a dose metric to one
# or more percentages of the VOI prescription. The summary CSV then reports the
# fraction of sampled courses that fell below each threshold, i.e. the plan's
# probability of under-dosing. This replaces the nominal PTV-coverage criterion
# when, as here, no PTV exists and geometric uncertainty is handled by sampling.
VOI_EVALUATIONS = [
    # --- Innermost 70 Gy level: no inner boost, so one definition is enough. ---
    {
        "structure": "0_CTV 70",
        "prescription_gy": 70.0,
        "metrics": ["volume", "dx", "dxxcc", "basic", "homogeneity", "vx_rx", "ci"],
        "dx_percent_volumes": [99.0, 98.0, 95.0, 50.0, 5.0, 2.0],
        "dx_absolute_volumes_cc": [0.03],
        "vx_rx_percents": [95.0, 100.0, 105.0, 107.0, 110.0],
        "ci_reference_structure": "Body",  # Required for "ci".
        "ci_reference_isodose_percent": 95.0,
        # Failure probability: fraction of courses below the threshold.
        "failure_thresholds_percent_rx": {"D98_Gy": [95.0, 100.0]},
    },
    # --- 60 Gy level, coverage: non-segmented (TG-263 default). ---
    {
        "structure": "0_CTV 60",
        "prescription_gy": 60.0,
        "metrics": ["volume", "dx", "vx_rx"],
        "dx_percent_volumes": [98.0, 95.0],
        "vx_rx_percents": [95.0, 100.0],
        "failure_thresholds_percent_rx": {"D98_Gy": [95.0, 100.0]},
    },
    # --- 60 Gy level, hotspot/homogeneity: segmented shell. ---
    {
        "structure": "0_CTV 60",
        "subtract_structures": ["0_CTV 70"],
        "prescription_gy": 60.0,
        "metrics": ["homogeneity", "dxxcc", "basic", "vx_rx"],
        "dx_absolute_volumes_cc": [0.03],
        "vx_rx_percents": [105.0, 107.0, 110.0],
    },
    # --- 52 Gy level, coverage: non-segmented (TG-263 default). ---
    {
        "structure": "0_CTV 52",
        "prescription_gy": 52.0,
        "metrics": ["volume", "dx", "vx_rx"],
        "dx_percent_volumes": [98.0, 95.0],
        "vx_rx_percents": [95.0, 100.0],
        "failure_thresholds_percent_rx": {"D98_Gy": [95.0, 100.0]},
    },
    # --- 52 Gy level, hotspot/homogeneity: segmented shell. Subtracting the
    # 60 Gy level is sufficient; it already contains the 70 Gy boost, so the
    # boost must not be subtracted a second time. ---
    {
        "structure": "0_CTV 52",
        "subtract_structures": ["0_CTV 60"],
        "prescription_gy": 52.0,
        "metrics": ["homogeneity", "dxxcc", "basic", "vx_rx"],
        "dx_absolute_volumes_cc": [0.03],
        "vx_rx_percents": [105.0, 107.0, 110.0],
    },
    # Copy a block for each additional OAR. Set prescription_gy only when a
    # prescription-relative metric is requested.
    #
    # ================= OARs: serial (near-maximum dose) =================
    # PRV structures already include a 3 mm isotropic expansion, so they are the
    # conservative choice. Both the organ and its PRV are listed here so the two
    # can be compared directly; delete either block if only one is wanted.
    {
        "structure": "SpinalCord",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "SpinalCord_PRV",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "Brainstem",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "Brainstem_PRV",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "Optic Chiasm",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "OpticChiasm_PRV",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "OpticNerve_L",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "OpticNerve_PRV_L",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "OpticNerve_R",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "OpticNerve_PRV_R",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    # The lens has no PRV structure in this data set.
    {
        "structure": "Lens_L",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    {
        "structure": "Lens_R",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
    #
    # ================= OARs: salivary (mean dose, Vx) =================
    # Each gland is evaluated separately because the clinical aim is to spare at
    # least one parotid. "Parotids" is the union of PARO L and PARO R and is
    # therefore omitted to avoid reporting the same dose twice.
    {
        "structure": "PARO L(Dr.)",
        "prescription_gy": None,
        "metrics": ["volume", "basic", "vx"],
        "vx_doses_gy": [20.0, 30.0, 40.0],
    },
    {
        "structure": "PARO R(Dr.)",
        "prescription_gy": None,
        "metrics": ["volume", "basic", "vx"],
        "vx_doses_gy": [20.0, 30.0, 40.0],
    },
    {
        "structure": "SUBMAN L(Dr.)",
        "prescription_gy": None,
        "metrics": ["volume", "basic", "vx"],
        "vx_doses_gy": [35.0, 40.0],
    },
    {
        "structure": "SUBMAN R(Dr.)",
        "prescription_gy": None,
        "metrics": ["volume", "basic", "vx"],
        "vx_doses_gy": [35.0, 40.0],
    },
    #
    # ================= OARs: swallowing (mean dose) =================
    {
        "structure": "CONSTRICTOR(Dr.)",
        "prescription_gy": None,
        "metrics": ["volume", "basic", "vx"],
        "vx_doses_gy": [50.0, 60.0],
    },
    {
        "structure": "Larynx",
        "prescription_gy": None,
        "metrics": ["volume", "basic", "vx"],
        "vx_doses_gy": [50.0, 60.0],
    },
    {
        "structure": "Oesophagus",
        "prescription_gy": None,
        "metrics": ["volume", "dxxcc", "basic"],
        "dx_absolute_volumes_cc": [0.03, 0.1],
    },
]
PROBABILISTIC_PERCENTILES = [2.0, 10.0, 50.0, 90.0, 95.0, 98.0, 99.5]
SPE_SUMMARY_CSV_FILENAME = "spe_metric_summary.csv"
SPE_COURSE_CSV_FILENAME = "spe_course_metrics.csv"
SPE_COURSE_LONG_CSV_FILENAME = "spe_course_metrics_long.csv"
SPE_PLAN_QUALITY_CSV_FILENAME = "spe_plan_quality.csv"
SPE_RUN_SETTINGS_CSV_FILENAME = "spe_run_settings.csv"
SPE_SAMPLE_CSV_FILENAME = "spe_fraction_scenarios.csv"
BATCH_SUMMARY_CSV_FILENAME = "patient_batch_summary.csv"
# Plain-text mirror of everything printed, so the run record is not lost when a
# terminal panel is closed. Written to OUTPUT_ROOT and truncated on each run.
RUN_LOG_FILENAME = "spe_run_log.txt"

# Columns of the one-row-per-VOI clinical summary. A metric that a VOI does not
# produce is left blank rather than filled with zero, so a blank always means
# "not evaluated" and never "evaluated as zero". Dose and volume columns hold the
# course-median (P50) value, named in the Statistic column so the file is
# self-describing; Prob_* columns are failure fractions, not percentiles.
PLAN_QUALITY_COLUMNS = [
    "Structure", "Role", "Prescription_Gy", "Statistic", "Volume_cc",
    "D98_Gy", "D95_Gy", "Dmean_Gy", "Dmax_Gy", "D2_Gy", "D0.03cc_Gy",
    "V100percentRx_percent", "V107percentRx_percent", "HI_ICRU83",
    "Prob_D98_below_95Rx_percent", "Prob_D98_below_100Rx_percent",
]

# Patient-specific settings override the defaults above. Keys are folder names.
# Copy complete VOI dictionaries; a patient's VOI list replaces the default list.
# "npy_value_scale" is the multiplier to Gy: 0.01 for cGy and 1.0 for Gy.
# "geometry_folder" is needed when NPY files are exported without RTSTRUCT/RTDOSE.
PATIENT_OVERRIDES = {
    "Anonymized_RT260745_27Nov26": {
        "n_fractions": 30,
        "geometry_folder": "DoseMatrix/Anonymized_RT260745",
    },
    # "Anonymized_RT260746": {
    #     "n_fractions": 25,
    #     "npy_value_scale": 0.01,
    #     "voi_evaluations": [
    #         {
    #             "structure": "CTV_50",
    #             "prescription_gy": 50.0,
    #             "metrics": ["volume", "dx", "basic", "vx_rx"],
    #             "dx_percent_volumes": [98.0, 95.0, 50.0, 2.0],
    #             "vx_rx_percents": [95.0, 100.0],
    #         },
    #     ],
    # },
}

# Alternative workflow: sum DICOM fraction doses on a common dose grid.
# Both output names are relative to each patient's output directory.
SUMMED_DOSE_FILENAME = None  # Example: "RD_total.dcm".
METRICS_CSV_FILENAME = "dicom_metrics.csv"
# =======================================================================


# ======================================================================
# 1. Dose-array loading and scenario identification
# ======================================================================
def find_npy_files(paths):
    """Collect unique NumPy dose arrays from files or directory paths."""
    files = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            files.extend(sorted(path.glob("*.npy")))
        elif path.is_file():
            if path.suffix.lower() != ".npy":
                sys.exit(f"Unsupported NumPy dose input: {path}")
            files.append(path)
        else:
            sys.exit(f"Path not found: {path}")

    unique_files = []
    seen_paths = set()
    for file_path in files:
        resolved_path = file_path.resolve()
        if resolved_path not in seen_paths:
            unique_files.append(file_path)
            seen_paths.add(resolved_path)
    if not unique_files:
        sys.exit("No NumPy dose files found in the specified paths.")
    return unique_files


def load_npy_dose(file_path, value_scale=None):
    """Load a 3D RayStation NumPy dose array and convert its values to Gy."""
    file_path = Path(file_path)
    if value_scale is None:
        value_scale = PATIENT_SETTINGS["npy_value_scale"]
    try:
        dose = np.load(file_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{file_path.name}: Cannot read NumPy dose array: {exc}") from exc
    if dose.ndim != 3 or 0 in dose.shape:
        sys.exit(f"{file_path.name}: Expected a non-empty 3D array, got {dose.shape}.")
    if not np.issubdtype(dose.dtype, np.number) or np.issubdtype(dose.dtype, np.complexfloating):
        sys.exit(f"{file_path.name}: Expected real numeric dose values, got {dose.dtype}.")
    if not np.isfinite(value_scale) or value_scale <= 0:
        raise ValueError("The patient's npy_value_scale must be positive.")
    if not np.all(np.isfinite(dose)):
        sys.exit(f"{file_path.name}: Dose values must all be finite.")
    if np.any(dose < 0):
        sys.exit(f"{file_path.name}: Dose values must be non-negative.")
    return dose.astype(np.float64) * value_scale



# ======================================================================
# 2. DICOM input discovery and geometry checks
# ======================================================================
def find_rtdose_files(paths):
    """Collect unique RT Dose files from the specified paths."""
    files = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            files.extend(sorted(path.iterdir()))
        elif path.is_file():
            files.append(path)
        else:
            sys.exit(f"Path not found: {path}")

    rtdose_files = []
    seen_paths = set()
    for file_path in files:
        try:
            resolved_path = file_path.resolve()
            if resolved_path in seen_paths:
                continue
            ds = pydicom.dcmread(file_path, stop_before_pixels=True)
        except (OSError, pydicom.errors.InvalidDicomError):
            continue  # Skip non-DICOM files.
        if getattr(ds, "Modality", "") == "RTDOSE":
            rtdose_files.append(file_path)
            seen_paths.add(resolved_path)
    if not rtdose_files:
        sys.exit("No RT Dose files found in the specified paths.")
    return rtdose_files


def as_value_list(value):
    """Return a DICOM element value as a list; single-valued elements stay iterable."""
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [value] if value else []
    try:
        return list(value)
    except TypeError:
        return [value]


def check_geometry(ref, ds, name):
    """Exit if a dose grid differs from the reference grid."""
    def get(d, tag, default=None):
        return getattr(d, tag, default)

    def plan_uid(d):
        plans = get(d, "ReferencedRTPlanSequence", [])
        return get(plans[0], "ReferencedSOPInstanceUID") if plans else None

    if ("ReferencedRTPlanSequence" not in ref
            or "ReferencedRTPlanSequence" not in ds):
        sys.exit("Dose grid mismatch (ReferencedRTPlanSequence): required "
                 "metadata missing.")
    # GridFrameOffsetVector is optional for single-frame doses; the comparison
    # below still catches a dataset that omits it while the other one has it.

    checks = [
        ("Rows / Columns", (get(ref, "Rows"), get(ref, "Columns")),
                           (get(ds, "Rows"), get(ds, "Columns"))),
        ("NumberOfFrames", get(ref, "NumberOfFrames", 1),
                           get(ds, "NumberOfFrames", 1)),
        ("ImagePositionPatient", list(get(ref, "ImagePositionPatient", [])),
                                 list(get(ds, "ImagePositionPatient", []))),
        ("PixelSpacing", list(get(ref, "PixelSpacing", [])),
                         list(get(ds, "PixelSpacing", []))),
        ("ImageOrientationPatient", [round(float(v), 8) for v in get(ref, "ImageOrientationPatient", [])],
                                    [round(float(v), 8) for v in get(ds, "ImageOrientationPatient", [])]),
        ("GridFrameOffsetVector", [round(float(v), 4) for v in as_value_list(get(ref, "GridFrameOffsetVector"))],
                                  [round(float(v), 4) for v in as_value_list(get(ds, "GridFrameOffsetVector"))]),
        ("PatientID", get(ref, "PatientID"), get(ds, "PatientID")),
        ("PatientName", str(get(ref, "PatientName", "")),
                     str(get(ds, "PatientName", ""))),
        ("PatientBirthDate", get(ref, "PatientBirthDate", ""),
                            get(ds, "PatientBirthDate", "")),
        ("PatientSex", get(ref, "PatientSex", ""),
                       get(ds, "PatientSex", "")),
        ("FrameOfReferenceUID", get(ref, "FrameOfReferenceUID"),
                               get(ds, "FrameOfReferenceUID")),
        ("StudyInstanceUID", get(ref, "StudyInstanceUID"),
                             get(ds, "StudyInstanceUID")),
        ("ReferencedRTPlanUID", plan_uid(ref), plan_uid(ds)),
        ("DoseType", str(get(ref, "DoseType", "")).upper(),
                     str(get(ds, "DoseType", "")).upper()),
    ]
    for label, a, b in checks:
        if a != b:
            sys.exit(f"Dose grid mismatch ({label}):\n  Reference: {a}\n  {name}: {b}\n"
                     "Resample all doses onto the same grid in the TPS before summation.")


def validate_fraction_metadata(ds, name):
    """Reject non-fraction doses to avoid double counting."""
    dose_type = str(getattr(ds, "DoseType", "")).upper()
    if dose_type != "PHYSICAL":
        sys.exit(f"{name}: Expected physical dose (DoseType = PHYSICAL), got "
                 f"{dose_type or 'missing'}. RBE-weighted or EQD2 dose requires "
                 "a separate validated calculation.")
    summation_type = getattr(ds, "DoseSummationType", "").upper()
    if summation_type != "FRACTION":
        sys.exit(f"{name}: Expected DoseSummationType = FRACTION, got "
                 f"{summation_type or 'missing'}. BEAM and PLAN doses may "
                 "already include multiple fractions and must not be summed blindly.")


# ======================================================================
# 3. Cumulative DICOM dose calculation
# ======================================================================
def sum_fractions(files):
    """Sum fraction doses in Gy and return the total and reference dataset."""
    total = None
    ref = None
    seen_uids = set()
    for file_path in files:
        ds = pydicom.dcmread(file_path)
        for tag in ("DoseUnits", "DoseGridScaling", "ImagePositionPatient",
                    "ImageOrientationPatient", "PixelSpacing", "Rows",
                    "Columns", "FrameOfReferenceUID",
                    "PatientID", "StudyInstanceUID", "SOPClassUID"):
            if tag not in ds:
                sys.exit(f"{file_path.name}: Missing required RT Dose tag {tag}.")
        if str(ds.DoseUnits).upper() != "GY":
            sys.exit(f"{file_path.name}: Unsupported DoseUnits = "
                     f"{ds.DoseUnits}; expected GY.")
        try:
            scaling = float(ds.DoseGridScaling)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{file_path.name}: Invalid DoseGridScaling.") from exc
        if not np.isfinite(scaling) or scaling <= 0:
            sys.exit(f"{file_path.name}: DoseGridScaling must be positive.")
        if UID(ds.SOPClassUID) != UID("1.2.840.10008.5.1.4.1.1.481.2"):
            sys.exit(f"{file_path.name}: Expected RT Dose Storage.")
        transfer_syntax = getattr(getattr(ds, "file_meta", None),
                                 "TransferSyntaxUID", None)
        if transfer_syntax is None:
            sys.exit(f"{file_path.name}: Missing DICOM transfer syntax.")
        if not UID(transfer_syntax).is_little_endian:
            sys.exit(f"{file_path.name}: Big-endian RT Dose is not supported.")
        validate_fraction_metadata(ds, file_path.name)
        sop_uid = getattr(ds, "SOPInstanceUID", None)
        if not sop_uid:
            sys.exit(f"{file_path.name}: Missing SOPInstanceUID.")
        if sop_uid in seen_uids:
            sys.exit(f"Duplicate RT Dose instance: {file_path.name}")
        seen_uids.add(sop_uid)
        if int(getattr(ds, "PixelRepresentation", 0)) != 0:
            sys.exit(f"{file_path.name}: Signed dose pixels are not supported.")
        dose = ds.pixel_array.astype(np.float64)
        if dose.ndim == 2:
            # A single-frame RT Dose may omit NumberOfFrames and decode as 2D.
            dose = dose[np.newaxis, ...]
        dose *= scaling
        planar_shape = (int(ds.Rows), int(ds.Columns))
        if dose.ndim != 3 or dose.shape[1:] != planar_shape:
            sys.exit(f"{file_path.name}: Expected {planar_shape} per dose plane, "
                     f"got {dose.shape}.")
        # Fall back to the decoded plane count when NumberOfFrames is absent.
        declared_frames = int(getattr(ds, "NumberOfFrames", dose.shape[0]))
        if dose.shape[0] != declared_frames:
            sys.exit(f"{file_path.name}: Decoded {dose.shape[0]} dose planes but "
                     f"NumberOfFrames is {declared_frames}.")
        if not np.all(np.isfinite(dose)) or np.any(dose < 0):
            sys.exit(f"{file_path.name}: Dose values must be finite and non-negative.")
        if total is None:
            total, ref = dose, ds
            log(f"  [Reference grid] {file_path.name}  Shape: {dose.shape}")
        else:
            check_geometry(ref, ds, file_path.name)
            total += dose
            log(f"  [Summed]        {file_path.name}")
    return total, ref


def build_summed_dataset(total, ref):
    """Create a 32-bit cumulative RT Dose with a new SOP Instance UID."""
    if total.ndim != 3 or total.size == 0 or not np.all(np.isfinite(total)):
        raise ValueError("The cumulative dose must be a finite 3D array.")
    summed = copy.deepcopy(ref)
    new_scaling = max(float(total.max()) / 4_000_000_000.0, 1e-9)
    encoded = np.rint(total / new_scaling)
    if encoded.max() > np.iinfo(np.uint32).max:
        raise ValueError("The cumulative dose exceeds the RT Dose storage range.")
    summed.DoseGridScaling = new_scaling
    summed.PixelData = encoded.astype(np.uint32).tobytes()
    summed.NumberOfFrames = int(total.shape[0])
    summed.BitsAllocated = 32
    summed.BitsStored = 32
    summed.HighBit = 31
    summed.PixelRepresentation = 0
    summed.DoseSummationType = "PLAN"
    summed.SeriesInstanceUID = pydicom.uid.generate_uid()
    # Fraction-specific references are not valid for a cumulative PLAN dose.
    for tag in ("ReferencedFractionGroupSequence", "ReferencedBeamSequence",
                "ReferencedBrachyApplicationSetupSequence"):
        if tag in summed:
            delattr(summed, tag)
    if hasattr(summed, "is_little_endian"):
        summed.is_little_endian = True
    # Keep dataset and file-meta identifiers consistent.
    summed.SOPInstanceUID = pydicom.uid.generate_uid()
    if not hasattr(summed, "file_meta"):
        summed.file_meta = pydicom.dataset.FileMetaDataset()
    summed.file_meta.MediaStorageSOPInstanceUID = summed.SOPInstanceUID
    summed.file_meta.MediaStorageSOPClassUID = summed.SOPClassUID
    summed.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    if not UID(summed.SOPClassUID).name == "RT Dose Storage":
        raise ValueError("The reference dataset is not an RT Dose object.")
    return summed


# ======================================================================
# 4. Structure selection, ROI reconstruction, and DVH metrics
# ======================================================================
def get_structures(rtss_ds):
    """Return ROI names indexed by their DICOM ROI numbers."""
    if "StructureSetROISequence" not in rtss_ds:
        sys.exit("No structures found in the RT Structure Set.")
    return {
        int(item.ROINumber): {"name": str(item.ROIName)}
        for item in rtss_ds.StructureSetROISequence
    }


def match_structure(structures, keyword):
    """Resolve an exact ROI name first, then a unique name substring."""
    if not keyword:
        sys.exit("A structure name is required in USER CONFIGURATION.")
    exact_hits = {
        number: item for number, item in structures.items()
        if keyword.upper() == item["name"].upper()
    }
    if len(exact_hits) == 1:
        return next(iter(exact_hits))
    hits = {
        number: item for number, item in structures.items()
        if keyword.upper() in item["name"].upper()
    }
    names = ", ".join(f"{number}:{item['name']}" for number, item in structures.items())
    if not hits:
        sys.exit(f"No structure name contains '{keyword}'. Available: {names}")
    if len(hits) > 1:
        matches = ", ".join(f"{k}:{v['name']}" for k, v in hits.items())
        sys.exit(f"'{keyword}' matches multiple structures: {matches}")
    return next(iter(hits))


def get_roi_contours(rtss_ds, roi):
    """Read planar polygon contours for one ROI."""
    for roi_contour in rtss_ds.get("ROIContourSequence", []):
        if int(roi_contour.ReferencedROINumber) == roi:
            return [
                np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
                for contour in roi_contour.get("ContourSequence", [])
                if getattr(contour, "ContourGeometricType", "") == "CLOSED_PLANAR"
                and int(contour.NumberOfContourPoints) >= 3
            ]
    return []


def _planar_coverage(polygons, grid_shape, row_spacing, column_spacing,
                     supersampling):
    """Rasterize same-plane contours and return relative coverage and distance."""
    margin = 2
    points = np.vstack(polygons)
    lower = np.floor(points.min(axis=0)).astype(int) - margin
    upper = np.ceil(points.max(axis=0)).astype(int) + margin
    if np.any(upper <= lower):
        return np.zeros(grid_shape, dtype=np.float32), None, lower, upper
    local_shape = upper - lower
    sampling = (row_spacing / supersampling, column_spacing / supersampling)
    binary_mask = np.zeros(local_shape * supersampling, dtype=bool)
    for polygon in polygons:
        # Convert center-based DICOM indices to subpixel edge coordinates.
        # Subpixel q is sampled at q + 0.5 in this coordinate system.
        local_polygon = polygon - lower
        vertices = (local_polygon + 0.5) * supersampling
        rows, columns = np.mgrid[:local_shape[0] * supersampling,
                                :local_shape[1] * supersampling]
        rows = rows + 0.5
        columns = columns + 0.5
        inside = np.zeros(local_shape * supersampling, dtype=bool)
        for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
            if start[0] == end[0]:
                continue
            crosses = (start[0] > rows) != (end[0] > rows)
            intersection = start[1] + ((rows - start[0]) * (end[1] - start[1])
                                      / (end[0] - start[0]))
            inside ^= crosses & (columns < intersection)
        binary_mask ^= inside
    if not np.any(binary_mask):
        return np.zeros(grid_shape, dtype=np.float32), None, lower, upper
    coverage = binary_mask.reshape(
        local_shape[0], supersampling, local_shape[1], supersampling,
    ).mean(axis=(1, 3)).astype(np.float32)
    distance_pad = 0
    if np.all(binary_mask):
        # Use exterior padding only for the signed-distance field.
        binary_mask = np.pad(binary_mask, 1)
        distance_pad = 1
    # The distance sign is used for shape-based interpolation between contours.
    # float32 halves the per-plane footprint; subpixel distances need no more.
    signed_distance = distance_transform_edt(binary_mask, sampling=sampling)
    signed_distance -= distance_transform_edt(~binary_mask, sampling=sampling)
    signed_distance = signed_distance.astype(np.float32)
    result = np.zeros(grid_shape, dtype=np.float32)
    output_lower = np.maximum(0, lower)
    output_upper = np.minimum(grid_shape, upper)
    if np.any(output_upper > output_lower):
        source_lower = output_lower - lower
        source_upper = source_lower + output_upper - output_lower
        result[output_lower[0]:output_upper[0],
               output_lower[1]:output_upper[1]] = coverage[
                   source_lower[0]:source_upper[0],
                   source_lower[1]:source_upper[1],
               ]
    return result, signed_distance, lower - distance_pad, upper + distance_pad


def _distance_samples(field, bounds, region, supersampling):
    """Evaluate a signed-distance field at dose-grid subpixel centers."""
    region_lower, region_upper = region
    region_shape = (np.asarray(region_upper, dtype=int)
                    - np.asarray(region_lower, dtype=int))
    high_resolution_shape = region_shape * supersampling
    if field is None:
        # Every sample lies outside the contour, so the interpolated mask is empty.
        return np.full(high_resolution_shape, -1.0, dtype=np.float32)
    origin = np.asarray(bounds[0] * supersampling, dtype=np.int64)
    rows, columns = np.mgrid[
        region_lower[0] * supersampling:region_upper[0] * supersampling,
        region_lower[1] * supersampling:region_upper[1] * supersampling,
    ]
    return map_coordinates(
        np.asarray(field, dtype=np.float32),
        [rows - origin[0], columns - origin[1]],
        order=1, mode="constant", cval=-1.0, prefilter=False,
    )


def rasterize_roi(rtss_ds, summed_ds, roi):
    """Reconstruct ROI relative volumes on the exported dose grid."""
    polygons = get_roi_contours(rtss_ds, roi)
    if not polygons:
        sys.exit(f"ROI {roi} has no supported planar contours.")
    for item in rtss_ds.StructureSetROISequence:
        if int(item.ROINumber) == roi:
            frame_uid = getattr(item, "ReferencedFrameOfReferenceUID", None)
            if frame_uid and frame_uid != summed_ds.FrameOfReferenceUID:
                sys.exit(f"ROI {roi} belongs to a different frame of reference.")
            break
    if int(MASK_SUPERSAMPLING) != MASK_SUPERSAMPLING or MASK_SUPERSAMPLING < 1:
        raise ValueError("MASK_SUPERSAMPLING must be a positive integer.")
    supersampling = int(MASK_SUPERSAMPLING)
    orientation = np.asarray(summed_ds.ImageOrientationPatient, dtype=float)
    if (orientation.shape != (6,) or not np.all(np.isfinite(orientation))
            or abs(float(orientation[:3] @ orientation[3:])) > 1e-6
            or not np.allclose(np.linalg.norm(orientation.reshape(2, 3), axis=1),
                               1.0, atol=1e-6)):
        sys.exit("Invalid ImageOrientationPatient in the dose grid.")
    row_cosines, column_cosines = orientation[:3], orientation[3:]
    normal = np.cross(row_cosines, column_cosines)
    if np.any(np.abs(normal) > 1e-6) and not np.allclose(
            np.abs(normal), [0, 0, 1], atol=1e-6):
        sys.exit("Only axial dose grids are supported for ROI metrics.")
    origin = np.asarray(summed_ds.ImagePositionPatient, dtype=float)
    row_spacing, column_spacing = map(float, summed_ds.PixelSpacing)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        sys.exit("Invalid ImagePositionPatient in the dose grid.")
    if not np.isfinite([row_spacing, column_spacing]).all() or min(
            row_spacing, column_spacing) <= 0:
        sys.exit("PixelSpacing must be positive.")
    grid_shape = (int(summed_ds.Rows), int(summed_ds.Columns))
    frame_count = int(getattr(summed_ds, "NumberOfFrames", 1))
    # A single-frame RT Dose may omit GridFrameOffsetVector; treat it as one plane.
    offsets = np.atleast_1d(np.asarray(
        getattr(summed_ds, "GridFrameOffsetVector", np.zeros(frame_count)),
        dtype=float))
    if (offsets.size != frame_count or not np.all(np.isfinite(offsets))
            or (frame_count > 1 and not np.allclose(
                np.diff(offsets), np.diff(offsets)[0], atol=1e-5))):
        sys.exit("DVH metrics require finite, uniformly spaced dose planes.")
    if frame_count > 1:
        slice_thickness = float(abs(np.diff(offsets)[0]))
    elif "SliceThickness" in summed_ds and float(summed_ds.SliceThickness) > 0:
        slice_thickness = float(summed_ds.SliceThickness)
    else:
        sys.exit("Single-frame dose requires a positive SliceThickness.")
    contour_groups = {}
    for polygon in polygons:
        if not np.all(np.isfinite(polygon)):
            sys.exit(f"ROI {roi} has non-finite contour coordinates.")
        position = float(np.median(polygon @ normal))
        if not np.allclose(polygon @ normal, position, atol=1e-3):
            sys.exit(f"ROI {roi} contains a non-planar contour.")
        contour_groups.setdefault(position, []).append(polygon)
    contour_groups = {
        position: [np.column_stack((
            (group_polygons - origin) @ column_cosines / row_spacing,
            (group_polygons - origin) @ row_cosines / column_spacing,
        )) for group_polygons in group]
        for position, group in contour_groups.items()
    }
    positions = sorted(contour_groups)
    relative_positions = ((np.asarray(positions) - origin @ normal)
                          / (normal @ normal))
    contour_covered = (
        (relative_positions >= offsets.min() - slice_thickness / 2)
        & (relative_positions <= offsets.max() + slice_thickness / 2)
    )
    if not np.all(contour_covered):
        log("  [Warning] ROI extends beyond the dose grid. Only covered "
              "voxels contribute to DVH statistics, as in RayStation.")
    plane_positions = ((origin[None, :] + offsets[:, None] * normal[None, :])
                       @ normal)
    planes = {}
    for frame, position in enumerate(plane_positions):
        if position < positions[0] - 1e-3 or position > positions[-1] + 1e-3:
            continue
        lower = [value for value in positions if value <= position + 1e-3]
        upper = [value for value in positions if value >= position - 1e-3]
        planes[frame] = (lower[-1], upper[0], position)
    if not planes:
        sys.exit("The selected ROI has no contours inside the dose grid.")
    mask = np.zeros((grid_shape[0], grid_shape[1], frame_count), dtype=np.float32)
    # Planes are visited in dose-grid order and a contour plane is dropped once
    # no later frame brackets it, so at most two planar distance fields are held
    # at a time. Caching every plane needs gigabytes for body-sized contours.
    frame_jobs = sorted(planes.items(), key=lambda entry: entry[1][2])
    pending = {}
    for _, (lower_position, upper_position, _) in frame_jobs:
        for key in (lower_position, upper_position):
            pending[key] = pending.get(key, 0) + 1
    planar_cache = {}
    for frame, (lower_position, upper_position, position) in frame_jobs:
        for key in (lower_position, upper_position):
            if key not in planar_cache:
                planar_cache[key] = _planar_coverage(
                    contour_groups[key], grid_shape,
                    row_spacing, column_spacing, supersampling)
        lower_data = planar_cache[lower_position]
        if lower_position == upper_position:
            mask[:, :, frame] = lower_data[0]
        else:
            weight = (position - lower_position) / (upper_position - lower_position)
            upper_data = planar_cache[upper_position]
            lower_bounds = np.array([lower_data[2], lower_data[3]])
            upper_bounds = np.array([upper_data[2], upper_data[3]])
            # Both fields are sampled on the same dose-grid region. Outside it the
            # interpolation falls back to cval, so it can never add coverage.
            region_lower = np.maximum(
                np.minimum(lower_bounds[0], upper_bounds[0]), 0)
            region_upper = np.minimum(
                np.maximum(lower_bounds[1], upper_bounds[1]), grid_shape)
            if np.all(region_upper > region_lower):
                region = (region_lower, region_upper)
                lower_distance = _distance_samples(
                    lower_data[1], lower_bounds, region, supersampling)
                upper_distance = _distance_samples(
                    upper_data[1], upper_bounds, region, supersampling)
                interpolated = ((1.0 - weight) * lower_distance
                                + weight * upper_distance)
                region_shape = region_upper - region_lower
                mask[region_lower[0]:region_upper[0],
                     region_lower[1]:region_upper[1], frame] = (
                    (interpolated >= 0.0).reshape(
                        region_shape[0], supersampling,
                        region_shape[1], supersampling,
                    ).mean(axis=(1, 3))
                )
        for key in (lower_position, upper_position):
            pending[key] -= 1
            if pending[key] <= 0:
                del planar_cache[key]
    if not np.any(mask):
        sys.exit("The selected ROI has no voxels inside the dose grid.")
    voxel_volume_cc = row_spacing * column_spacing * slice_thickness / 1000.0
    return mask.transpose(2, 0, 1), voxel_volume_cc


def dose_at_volume(dose_values, voxel_weights, volume_cc):
    """Return the discrete minimum dose accumulated by the hottest volume."""
    dose_values = np.asarray(dose_values, dtype=float)
    voxel_weights = np.asarray(voxel_weights, dtype=float)
    if dose_values.ndim != 1 or dose_values.shape != voxel_weights.shape:
        raise ValueError("Dose values and voxel weights must be aligned 1D arrays.")
    if (not np.all(np.isfinite(dose_values))
            or not np.all(np.isfinite(voxel_weights))
            or np.any(voxel_weights < 0) or np.sum(voxel_weights) <= 0):
        raise ValueError("Dose values must be finite and voxel weights positive.")
    total_volume_cc = np.sum(voxel_weights)
    if not np.isfinite(volume_cc) or volume_cc <= 0:
        raise ValueError("Volume must be positive.")
    if volume_cc > total_volume_cc + 1e-9:
        return float("nan")
    order = np.argsort(-dose_values, kind="stable")
    cumulative_volume_cc = np.cumsum(voxel_weights[order])
    tolerance = max(1e-9, total_volume_cc * 1e-9)
    index = int(np.searchsorted(
        cumulative_volume_cc + tolerance, volume_cc, side="left"))
    return float(dose_values[order[min(index, len(order) - 1)]])


def volume_receiving_dose(dose_values, voxel_weights, dose_gy):
    """Return the volume and percentage receiving at least the requested dose."""
    tolerance = max(1e-12, abs(dose_gy) * 1e-12)
    volume_cc = float(np.sum(voxel_weights[dose_values >= dose_gy - tolerance]))
    return volume_cc, 100.0 * volume_cc / np.sum(voxel_weights)


def compute_metrics(dose_array, target_mask, voxel_volume_cc, settings,
                    reference_mask=None):
    """Calculate only the metric groups selected for one evaluation VOI."""
    dose_array = np.asarray(dose_array, dtype=float)
    target_mask = np.asarray(target_mask, dtype=float)
    if dose_array.shape != target_mask.shape:
        raise ValueError("Dose and target masks must share a grid.")
    if not np.isfinite(voxel_volume_cc) or voxel_volume_cc <= 0:
        raise ValueError("Voxel volume must be positive.")
    if (not np.all(np.isfinite(target_mask)) or np.any(target_mask < 0)
            or np.any(target_mask > 1)):
        raise ValueError("ROI relative volumes must be between zero and one.")
    target_voxels = target_mask > 0
    target_doses = dose_array[target_voxels]
    target_weights = target_mask[target_voxels] * voxel_volume_cc
    if target_doses.size == 0:
        raise ValueError("The target mask is empty.")
    if not np.all(np.isfinite(target_doses)):
        raise ValueError("Target doses must be finite.")
    target_volume_cc = float(np.sum(target_weights))
    metrics = {}
    selected = set(settings["metrics"])
    if "volume" in selected:
        metrics["Volume_cc"] = target_volume_cc
    if "dx" in selected:
        for percent in settings["dx_percent_volumes"]:
            metrics[f"D{percent:g}_Gy"] = dose_at_volume(
                target_doses, target_weights, target_volume_cc * percent / 100.0)
    if "dxxcc" in selected:
        for volume_cc in settings["dx_absolute_volumes_cc"]:
            metrics[f"D{volume_cc:g}cc_Gy"] = dose_at_volume(
                target_doses, target_weights, volume_cc)

    if selected & {"basic", "homogeneity", "hi_rx"}:
        if "basic" in selected:
            mean_dose = float(np.sum(target_doses * target_weights) / target_volume_cc)
            variance = float(np.sum(
                (target_doses - mean_dose) ** 2 * target_weights) / target_volume_cc)
            metrics["Dmean_Gy"] = mean_dose
            metrics["Dstd_Gy"] = np.sqrt(max(0.0, variance))
            metrics["Dmin_Gy"] = float(np.min(target_doses))
            metrics["Dmax_Gy"] = float(np.max(target_doses))
        if selected & {"homogeneity", "hi_rx"}:
            d2 = dose_at_volume(target_doses, target_weights, target_volume_cc * 0.02)
            d98 = dose_at_volume(target_doses, target_weights, target_volume_cc * 0.98)
            if "homogeneity" in selected:
                d50 = dose_at_volume(
                    target_doses, target_weights, target_volume_cc * 0.5)
                metrics["HI_ICRU83"] = (d2 - d98) / d50 if d50 > 0 else float("nan")
            if "hi_rx" in selected:
                metrics["HI_D2minusD98_over_Rx"] = (
                    d2 - d98) / settings["prescription_gy"]
    if "vx" in selected:
        for dose_gy in settings["vx_doses_gy"]:
            volume_cc, volume_percent = volume_receiving_dose(
                target_doses, target_weights, dose_gy)
            metrics[f"V{dose_gy:g}Gy_cc"] = volume_cc
            metrics[f"V{dose_gy:g}Gy_percent"] = volume_percent
    if "vx_rx" in selected:
        for percent in settings["vx_rx_percents"]:
            dose_gy = settings["prescription_gy"] * percent / 100.0
            _, volume_percent = volume_receiving_dose(
                target_doses, target_weights, dose_gy)
            metrics[f"V{percent:g}percentRx_percent"] = volume_percent

    if "ci" in selected:
        if reference_mask.shape != target_mask.shape:
            raise ValueError("Reference and target masks must share a grid.")
        if (not np.all(np.isfinite(reference_mask))
                or np.any(reference_mask < 0) or np.any(reference_mask > 1)):
            raise ValueError("Reference ROI relative volumes must be in [0, 1].")
        evaluation_weights = np.maximum(reference_mask, target_mask)
        isodose_gy = (settings["prescription_gy"]
                      * settings["ci_reference_isodose_percent"] / 100.0)
        isodose_tolerance = max(1e-12, isodose_gy * 1e-12)
        isodose_voxels = dose_array >= isodose_gy - isodose_tolerance
        target_isodose_cc = float(np.sum(
            target_mask[isodose_voxels]) * voxel_volume_cc)
        reference_isodose_cc = float(np.sum(
            evaluation_weights[isodose_voxels]) * voxel_volume_cc)
        metrics[f"CI_Paddick_{isodose_gy:g}Gy"] = (
            target_isodose_cc ** 2 / (target_volume_cc * reference_isodose_cc)
            if reference_isodose_cc > 0 else float("nan"))
        metrics[f"CI_RTOG_{isodose_gy:g}Gy"] = (
            reference_isodose_cc / target_volume_cc
            if reference_isodose_cc > 0 else float("nan"))
    return metrics


def expected_metric_names(settings):
    """List the metric columns compute_metrics emits for one VOI definition.

    Mirrors the key generation in compute_metrics so configuration typos in
    failure_thresholds_percent_rx are caught before the long course loop starts.
    """
    selected = set(settings["metrics"])
    names = []
    if "volume" in selected:
        names.append("Volume_cc")
    if "dx" in selected:
        names += [f"D{percent:g}_Gy" for percent in settings["dx_percent_volumes"]]
    if "dxxcc" in selected:
        names += [f"D{volume:g}cc_Gy"
                  for volume in settings["dx_absolute_volumes_cc"]]
    if "basic" in selected:
        names += ["Dmean_Gy", "Dstd_Gy", "Dmin_Gy", "Dmax_Gy"]
    if "homogeneity" in selected:
        names.append("HI_ICRU83")
    if "hi_rx" in selected:
        names.append("HI_D2minusD98_over_Rx")
    if "vx" in selected:
        for dose_gy in settings["vx_doses_gy"]:
            names += [f"V{dose_gy:g}Gy_cc", f"V{dose_gy:g}Gy_percent"]
    if "vx_rx" in selected:
        names += [f"V{percent:g}percentRx_percent"
                  for percent in settings["vx_rx_percents"]]
    if "ci" in selected:
        isodose_gy = (settings["prescription_gy"]
                      * settings["ci_reference_isodose_percent"] / 100.0)
        names += [f"CI_Paddick_{isodose_gy:g}Gy", f"CI_RTOG_{isodose_gy:g}Gy"]
    return names


# ======================================================================
# 5. SPE dose-grid and probabilistic-evaluation helpers
# ======================================================================
SCENARIO_FILE_PATTERN = re.compile(
    r"^dose_dx_(?P<dx>-?(?:\d+(?:\.\d*)?|\.\d+))"
    r"_dy_(?P<dy>-?(?:\d+(?:\.\d*)?|\.\d+))"
    r"_dz_(?P<dz>-?(?:\d+(?:\.\d*)?|\.\d+))"
    r"_error_(?P<range>-?(?:\d+(?:\.\d*)?|\.\d+))\.npy$"
)
DICOM_GRID_TAGS = (
    "Rows", "Columns", "NumberOfFrames", "ImagePositionPatient",
    "ImageOrientationPatient", "PixelSpacing", "GridFrameOffsetVector",
    "FrameOfReferenceUID", "PatientID", "StudyInstanceUID",
)


def load_rtdose_metadata(file_path):
    """Read an RT Dose header and validate its dose-grid tags."""
    ds = pydicom.dcmread(file_path, stop_before_pixels=True)
    if getattr(ds, "Modality", "") != "RTDOSE":
        raise ValueError(f"Expected RT Dose Storage: {file_path}")
    if str(getattr(ds, "DoseUnits", "")).upper() != "GY":
        raise ValueError(f"{file_path.name}: DoseUnits must be GY.")
    for tag in DICOM_GRID_TAGS:
        if tag not in ds:
            raise ValueError(f"{file_path.name}: Missing dose-grid tag {tag}.")
    return ds


def select_rtdose_grid(paths, configured_path=None):
    """Select one unambiguous plan-level RBE dose as the geometry reference."""
    if configured_path is not None:
        file_path = resolve_path(configured_path)
        if not file_path.is_file():
            sys.exit(f"Configured RT Dose not found: {file_path}")
        return load_rtdose_metadata(file_path)

    candidates = []
    for input_path in paths:
        files = sorted(input_path.glob("*.dcm")) if input_path.is_dir() else [input_path]
        for file_path in files:
            try:
                ds = pydicom.dcmread(file_path, stop_before_pixels=True)
            except (OSError, pydicom.errors.InvalidDicomError):
                continue
            if (getattr(ds, "Modality", "") == "RTDOSE"
                    and str(getattr(ds, "DoseSummationType", "")).upper() == "PLAN"):
                candidates.append((file_path, ds))
    if not candidates:
        sys.exit("SPE requires an RT Dose grid. Set RTDOSE_PATH explicitly.")
    effective = [item for item in candidates
                 if str(item[1].get("DoseType", "")).upper() == "EFFECTIVE"]
    if len(effective) == 1:
        return effective[0][1]
    if len(candidates) == 1:
        return candidates[0][1]
    names = ", ".join(path.name for path, _ in candidates)
    sys.exit("Multiple plan-level RT Dose files found. Set RTDOSE_PATH to one "
             f"of them; geometry is shared by the NPY scenarios. Files: {names}")


def build_spe_grid():
    """Construct the paper's clipped Cartesian setup grid and range nodes."""
    settings = PATIENT_SETTINGS
    combined_sigma = math.hypot(
        settings["sigma_systematic_setup_mm"], settings["sigma_random_setup_mm"])
    setup_limit = settings["setup_grid_radius_sigmas"] * combined_sigma
    range_limit = settings["range_grid_radius_sigmas"] * settings["sigma_range_percent"]
    setup_levels = np.linspace(
        -setup_limit, setup_limit, settings["setup_grid_order"])
    range_nodes = np.linspace(
        -range_limit, range_limit, settings["range_grid_order"])
    setup_nodes = np.array(np.meshgrid(
        setup_levels, setup_levels, setup_levels, indexing="ij"
    )).reshape(3, -1).T
    setup_nodes = setup_nodes[
        np.linalg.norm(setup_nodes, axis=1) <= setup_limit + 1e-9]
    if not len(setup_nodes) or not len(range_nodes):
        raise ValueError(f"{settings['patient_folder']}: empty SPE grid.")
    return setup_nodes, range_nodes


def get_dose_shape(dose_ds):
    """Return the common array order used by RT Dose and RayStation NPY."""
    return (int(dose_ds.NumberOfFrames), int(dose_ds.Rows), int(dose_ds.Columns))


def load_spe_scenarios(paths, expected_shape):
    """Match every NPY file to exactly one predefined SPE error-grid node."""
    setup_nodes, range_nodes = build_spe_grid()
    files = find_npy_files(paths)
    arrays = {}
    fingerprints = {}
    started = time.perf_counter()
    for index, file_path in enumerate(files, start=1):
        if index % 25 == 0 or index == len(files):
            progress_line(f"  Read {index}/{len(files)} scenario doses "
                          f"({index / len(files) * 100:5.1f}%) | "
                          f"{time.perf_counter() - started:.1f} s",
                          final=index == len(files))
        match = SCENARIO_FILE_PATTERN.fullmatch(file_path.name)
        if match is None:
            raise ValueError(f"Unrecognized SPE scenario filename: {file_path.name}")
        error = np.array([float(match.group(name))
                          for name in ("dx", "dy", "dz", "range")])
        setup_index = int(np.argmin(np.linalg.norm(
            setup_nodes - error[:3], axis=1)))
        range_index = int(np.argmin(np.abs(range_nodes - error[3])))
        key = (setup_index, range_index)
        if key in arrays:
            raise ValueError(f"Duplicate SPE error-grid node: {file_path.name}")
        expected_error = np.r_[setup_nodes[setup_index], range_nodes[range_index]]
        if not np.allclose(error, expected_error, atol=5e-5, rtol=0.0):
            raise ValueError(
                f"{file_path.name}: Error values {error} do not match the "
                f"configured SPE grid node {expected_error}.")
        dose = load_npy_dose(file_path)
        if dose.shape != expected_shape:
            raise ValueError(
                f"{file_path.name}: Shape {dose.shape} differs from the RT Dose "
                f"grid {expected_shape}; array order must be [z, y, x].")
        arrays[key] = dose.astype(np.float32)
        fingerprints.setdefault(hashlib.sha256(
            dose.tobytes()).hexdigest(), []).append(file_path.name)
    expected_keys = {(setup_index, range_index)
                     for setup_index in range(len(setup_nodes))
                     for range_index in range(len(range_nodes))}
    missing = sorted(expected_keys - set(arrays))
    unexpected = sorted(set(arrays) - expected_keys)
    if missing or unexpected:
        raise ValueError(
            f"Incomplete SPE dose grid: missing {len(missing)}, unexpected "
            f"{len(unexpected)} nodes. Expected {len(expected_keys)} files.")
    log(f"Validated {len(arrays)} SPE scenarios: "
          f"{len(setup_nodes)} setup x {len(range_nodes)} range nodes "
          f"in {time.perf_counter() - started:.1f} s.")
    PATIENT_SETTINGS["distinct_scenarios"] = len(fingerprints)
    if len(fingerprints) == 1:
        log("  [WARNING] All NPY arrays are bit-identical. The workflow can "
              "be tested, but the resulting distribution is not a meaningful "
              "robustness evaluation until scenario doses are recalculated.")
    elif len(fingerprints) < len(arrays):
        log(f"  [WARNING] Only {len(fingerprints)} distinct arrays for "
              f"{len(arrays)} scenarios; check the dose export.")
    return arrays, setup_nodes, range_nodes


def map_spe_fractions(rng):
    """Sample continuous course errors and map them to nearest grid doses.

    The sampling distributions are not truncated at the dose-grid boundaries.
    Errors outside the grid therefore map to the nearest boundary scenario.
    """
    settings = PATIENT_SETTINGS
    n_courses = settings["n_courses"]
    n_fractions = settings["n_fractions"]
    systematic = rng.normal(
        0.0, settings["sigma_systematic_setup_mm"], size=(n_courses, 3))
    range_errors = rng.normal(0.0, settings["sigma_range_percent"], size=n_courses)
    random = rng.normal(
        0.0, settings["sigma_random_setup_mm"], size=(n_courses, n_fractions, 3))
    setup_nodes, range_nodes = build_spe_grid()
    scenario_indices = np.empty((n_courses, n_fractions), dtype=np.int32)
    sample_rows = []
    log(f"Mapping {n_courses * n_fractions:,} fraction errors to "
          f"{len(setup_nodes) * len(range_nodes)} grid doses...")
    started = time.perf_counter()
    next_report = started + PROGRESS_INTERVAL_SECONDS
    for course in range(n_courses):
        now = time.perf_counter()
        if course + 1 == n_courses or now >= next_report:
            progress_line(f"  Mapped {course + 1}/{n_courses} courses "
                          f"({(course + 1) / n_courses * 100:5.1f}%) | "
                          f"{now - started:.1f} s",
                          final=course + 1 == n_courses)
            next_report = now + PROGRESS_INTERVAL_SECONDS
        for fraction in range(n_fractions):
            total_setup = systematic[course] + random[course, fraction]
            distances = np.linalg.norm(setup_nodes - total_setup, axis=1)
            setup_index = int(np.argmin(distances))
            range_index = int(np.argmin(np.abs(range_nodes - range_errors[course])))
            scenario_indices[course, fraction] = setup_index * len(range_nodes) + range_index
            sample_rows.append((
                course + 1, fraction + 1,
                *systematic[course], range_errors[course],
                *random[course, fraction], *total_setup,
                setup_index, range_index,
                *setup_nodes[setup_index], range_nodes[range_index],
                math.sqrt(distances[setup_index]),
            ))
    return scenario_indices, sample_rows


def combine_roi_masks(name, base_mask, add_masks, subtract_masks):
    """Apply (base + additions) - subtractions on relative-voxel coverage.

    Masks store the fraction of each dose voxel covered by the contour, so the
    operations are applied to those fractions and stay consistent with the
    partial-volume DVH used elsewhere. Subtracting an inner SIB level therefore
    removes exactly the volume that level occupies, without resampling.
    """
    combined = np.array(base_mask, dtype=np.float32)
    for label, mask in add_masks:
        combined += mask
    for label, mask in subtract_masks:
        combined -= mask
    combined = np.clip(combined, 0.0, 1.0)
    if not np.any(combined > 0):
        raise ValueError(f"VOI '{name}' is empty after applying structure "
                         "boolean operations. Check add_structures and "
                         "subtract_structures.")
    return combined


def describe_roi(name, add_names, subtract_names):
    """Build a readable VOI label for logs and CSV headers."""
    parts = [name]
    if add_names:
        parts.append("+ " + " + ".join(add_names))
    if subtract_names:
        parts.append("- " + " - ".join(subtract_names))
    return " ".join(parts)


def prepare_roi_evaluations(rtss_ds, dose_ds):
    """Resolve all configured VOIs and reconstruct each mask exactly once."""
    structures = get_structures(rtss_ds)
    prepared = []
    mask_cache = {}
    rasterize_seconds = 0.0

    def cached_mask(roi_number):
        """Rasterize one ROI once and reuse it across VOI definitions."""
        nonlocal rasterize_seconds
        cached_name = structures[roi_number]["name"]
        if cached_name not in mask_cache:
            started = time.perf_counter()
            progress_line(f"    Rasterizing '{cached_name}' "
                          f"(ROI #{roi_number}, {len(mask_cache) + 1} unique so far)",
                          final=True)
            mask_cache[cached_name] = rasterize_roi(rtss_ds, dose_ds, roi_number)
            rasterize_seconds += time.perf_counter() - started
        return mask_cache[cached_name]

    total_vois = len(PATIENT_SETTINGS["voi_evaluations"])
    started = time.perf_counter()
    for index, settings in enumerate(PATIENT_SETTINGS["voi_evaluations"], start=1):
        roi = match_structure(structures, settings["structure"])
        name = structures[roi]["name"]
        base_mask, voxel_volume_cc = cached_mask(roi)
        add_masks, subtract_masks = [], []
        for keyword in settings.get("add_structures") or []:
            extra_roi = match_structure(structures, keyword)
            extra_mask, extra_voxel_cc = cached_mask(extra_roi)
            if not np.isclose(extra_voxel_cc, voxel_volume_cc):
                raise ValueError("Combined structures use different voxel volumes.")
            add_masks.append((structures[extra_roi]["name"], extra_mask))
        for keyword in settings.get("subtract_structures") or []:
            extra_roi = match_structure(structures, keyword)
            extra_mask, extra_voxel_cc = cached_mask(extra_roi)
            if not np.isclose(extra_voxel_cc, voxel_volume_cc):
                raise ValueError("Combined structures use different voxel volumes.")
            subtract_masks.append((structures[extra_roi]["name"], extra_mask))
        target_mask = combine_roi_masks(name, base_mask, add_masks, subtract_masks)
        label = describe_roi(name,
                             [m[0] for m in add_masks],
                             [m[0] for m in subtract_masks])
        reference_mask = None
        if "ci" in settings["metrics"]:
            reference_roi = match_structure(
                structures, settings["ci_reference_structure"])
            reference_mask, reference_volume_cc = cached_mask(reference_roi)
            if not np.isclose(reference_volume_cc, voxel_volume_cc):
                raise ValueError("Target and CI-reference voxel volumes differ.")
        log(f"  [{index}/{total_vois}] {label} (ROI #{roi}); "
              f"metrics: {', '.join(settings['metrics'])}; "
              f"{np.count_nonzero(target_mask)} nonzero-grid voxels; "
              f"{time.perf_counter() - started:.1f} s elapsed.")
        prepared.append((label, target_mask, voxel_volume_cc, settings,
                         reference_mask))
    log(f"  Rasterized {len(mask_cache)} unique ROIs in "
        f"{rasterize_seconds:.1f} s.")
    return prepared


def accumulate_course_metrics(scenarios, scenario_indices, prepared_rois):
    """Calculate selected metrics for every VOI after summing each course."""
    results = []
    start = time.perf_counter()
    n_range_nodes = PATIENT_SETTINGS["range_grid_order"]
    n_courses = PATIENT_SETTINGS["n_courses"]
    # Report on a time interval rather than a fixed count, so the terminal stays
    # informative whether one course costs 0.2 s or several seconds.
    next_report = start + PROGRESS_INTERVAL_SECONDS
    for course, indices in enumerate(scenario_indices):
        total = None
        for index in indices:
            key = divmod(int(index), n_range_nodes)
            if total is None:
                total = scenarios[key].astype(np.float64)
            else:
                total += scenarios[key]
        row = {"Course": course + 1}
        for name, mask, voxel_volume_cc, settings, reference_mask in prepared_rois:
            metrics = compute_metrics(
                total, mask, voxel_volume_cc, settings, reference_mask)
            row.update({f"{name} | {key}": value for key, value in metrics.items()})
        results.append(row)
        now = time.perf_counter()
        done = course + 1
        if done == n_courses or now >= next_report:
            elapsed = now - start
            rate = done / elapsed if elapsed > 0 else 0.0
            remaining = (n_courses - done) / rate if rate > 0 else float("nan")
            progress_line(
                f"  Courses {done}/{n_courses} "
                f"({done / n_courses * 100:5.1f}%) | "
                f"elapsed {elapsed / 60:5.1f} min | "
                f"remaining {remaining / 60:5.1f} min | "
                f"{rate:5.2f} courses/s",
                final=done == n_courses)
            next_report = now + PROGRESS_INTERVAL_SECONDS
    return results


# ======================================================================
# 6. CSV output and probabilistic summaries
# ======================================================================
def format_csv_value(value):
    """Use one numeric format for all CSV outputs."""
    if isinstance(value, (float, np.floating)):
        return f"{value:.10g}"
    return value


def write_csv(file_path, rows, fieldnames=None):
    """Write rows with UTF-8 BOM for compatibility with spreadsheet software."""
    if file_path is None:
        return
    file_path = resolve_path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write an empty result table: {file_path}")
    if fieldnames is None:
        # Keep a stable schema if a selected metric is NaN for an entire course.
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    try:
        with file_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: format_csv_value(row[key]) if key in row else ""
                    for key in fieldnames})
    except PermissionError as exc:
        raise OSError(f"Cannot overwrite CSV; close it in other programs or change "
                      f"the configured output path: {file_path}") from exc
    log(f"Saved: {file_path}")


def summarize_course_metrics(course_metrics, voi_settings=None):
    """Summarize each VOI-metric distribution with course-level percentiles.

    When a VOI configures failure_thresholds_percent_rx, an extra column reports
    the fraction of courses in which the metric fell below that fraction of the
    prescription dose. That fraction is the plan's failure probability under the
    sampled setup and range errors, which is the SPE replacement for a nominal
    PTV coverage criterion.
    """
    voi_settings = voi_settings or {}
    rows = []
    for column in course_metrics[0]:
        if column == "Course":
            continue
        structure, metric = column.split(" | ", 1)
        values = np.array([row[column] for row in course_metrics], dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            log(f"  [Warning] {column} is undefined for every course; "
                  "its summary values are NaN.")
        row = {"Structure": structure, "Metric": metric,
               "ValidCourses": len(finite),
               "Mean": np.mean(finite) if finite.size else float("nan"),
               "SD": np.std(finite, ddof=1) if finite.size > 1 else (
                   0.0 if finite.size == 1 else float("nan"))}
        for percentile in PROBABILISTIC_PERCENTILES:
            row[f"P{percentile:g}"] = (
                np.percentile(finite, percentile) if finite.size else float("nan"))
        settings = voi_settings.get(structure, {})
        prescription = settings.get("prescription_gy")
        thresholds = (settings.get("failure_thresholds_percent_rx") or {}).get(metric)
        if thresholds and prescription and finite.size:
            for threshold in thresholds:
                dose_limit = prescription * threshold / 100.0
                row[f"FracBelow_{threshold:g}percentRx"] = float(
                    np.count_nonzero(finite < dose_limit) / finite.size)
        rows.append(row)
    return rows


def course_long_rows(course_metrics):
    """Reshape the wide course table into Course/Structure/Metric/Value rows.

    The wide table is convenient for plotting one metric across courses; this
    long form is convenient for filtering, grouping and pivoting. Both are
    written so neither use case has to reshape by hand.
    """
    rows = []
    for course_row in course_metrics:
        course = course_row["Course"]
        for column, value in course_row.items():
            if column == "Course":
                continue
            structure, metric = column.split(" | ", 1)
            rows.append({"Course": course, "Structure": structure,
                         "Metric": metric, "Value": value})
    return rows


def plan_quality_rows(summary, prepared_rois):
    """Build the one-row-per-VOI summary from the probabilistic statistics.

    Values are the course median (P50) so the table answers "what does a typical
    course deliver". A VOI is labelled Target when a prescription dose resolves,
    because that is exactly what activates prescription-relative metrics.
    """
    percentile_by_metric = {
        f"Prob_D98_below_{threshold:g}Rx_percent": (f"FracBelow_{threshold:g}percentRx")
        for threshold in (95.0, 100.0)
    }
    rows = []
    for name, _, _, settings, _ in prepared_rois:
        prescription = settings.get("prescription_gy")
        row = {column: "" for column in PLAN_QUALITY_COLUMNS}
        row["Structure"] = name
        row["Role"] = "Target" if prescription else "OAR"
        row["Prescription_Gy"] = prescription if prescription else ""
        row["Statistic"] = "P50"
        for entry in summary:
            if entry["Structure"] != name:
                continue
            metric = entry["Metric"]
            if metric in PLAN_QUALITY_COLUMNS:
                value = entry.get("P50")
                row[metric] = value if np.isfinite(value) else ""
            for column, source in percentile_by_metric.items():
                if metric == "D98_Gy" and source in entry:
                    # Fraction of courses below the threshold, reported in percent.
                    row[column] = 100.0 * entry[source]
        rows.append(row)
    return rows


def run_settings_rows(dose_inputs, dose_ds, rtss_ds, n_scenarios):
    """Record everything needed to reproduce this run."""
    settings = PATIENT_SETTINGS
    npy_folders = sorted({str(Path(path)) for path in dose_inputs})
    records = [
        ("Timestamp", time.strftime("%Y-%m-%d %H:%M:%S")),
        ("PatientFolder", settings["patient_folder"]),
        ("GeometryFolder", str(settings["geometry_folder"])),
        ("DoseInputPaths", " | ".join(npy_folders)),
        ("ReferenceRTDoseUID", str(dose_ds.SOPInstanceUID)),
        ("ReferenceRTDoseType", str(getattr(dose_ds, "DoseType", ""))),
        ("RTSSFile", Path(str(getattr(rtss_ds, "filename", ""))).name),
        ("DoseGridShape_zyx", " x ".join(str(v) for v in get_dose_shape(dose_ds))),
        ("PixelSpacing_mm", " x ".join(str(v) for v in dose_ds.PixelSpacing)),
        ("N_Fractions", settings["n_fractions"]),
        ("N_Courses", settings["n_courses"]),
        ("DistinctScenarioFiles", n_scenarios),
        ("SetupGridOrder", settings["setup_grid_order"]),
        ("RangeGridOrder", settings["range_grid_order"]),
        ("SetupGridRadiusSigmas", settings["setup_grid_radius_sigmas"]),
        ("RangeGridRadiusSigmas", settings["range_grid_radius_sigmas"]),
        ("Sigma_SystematicSetup_mm", settings["sigma_systematic_setup_mm"]),
        ("Sigma_RandomSetup_mm", settings["sigma_random_setup_mm"]),
        ("Sigma_Range_percent", settings["sigma_range_percent"]),
        ("RandomSeed", settings["random_seed"]),
        ("NpyValueScale", settings["npy_value_scale"]),
        ("MaskSupersampling", MASK_SUPERSAMPLING),
        ("ProbabilisticPercentiles", ", ".join(f"{v:g}" for v in PROBABILISTIC_PERCENTILES)),
        ("NumVOIs", len(settings["voi_evaluations"])),
    ]
    return [{"Parameter": key, "Value": value} for key, value in records]


def spe_sample_rows(sample_rows):
    """Attach explicit column names to the fraction-level audit trail."""
    names = [
        "Course", "Fraction", "SystematicX_mm", "SystematicY_mm",
        "SystematicZ_mm", "RangeError_percent", "RandomX_mm", "RandomY_mm",
        "RandomZ_mm", "TotalSetupX_mm", "TotalSetupY_mm", "TotalSetupZ_mm",
        "SetupGridIndex", "RangeGridIndex", "MappedDx_mm", "MappedDy_mm",
        "MappedDz_mm", "MappedRange_percent", "SetupMappingDistance_mm",
    ]
    return [dict(zip(names, row)) for row in sample_rows]


# ======================================================================
# 7. Shared input validation and run workflows
# ======================================================================
def resolve_path(path):
    """Resolve a configured path relative to the project folder."""
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path.resolve()


def discover_patient_folders():
    """Discover immediate patient subfolders or validate an explicit selection."""
    root = resolve_path(PATIENT_ROOT)
    if not root.is_dir():
        raise ValueError(f"Patient root folder not found: {root}")
    if PATIENT_FOLDERS is None:
        folders = sorted(path for path in root.iterdir() if path.is_dir())
    else:
        folders = [root / name for name in PATIENT_FOLDERS]
    if not folders:
        raise ValueError(f"No patient subfolders found under {root}")
    if PATIENT_FOLDERS is not None:
        # Explicit selections are reported as per-patient failures, not a batch abort.
        return [root / name for name in PATIENT_FOLDERS]
    return folders


def validate_patient_configuration():
    """Reject invalid settings for the current patient before processing."""
    settings = PATIENT_SETTINGS
    label = settings["patient_folder"]
    positive_integers = {
        "n_courses": settings["n_courses"],
        "n_fractions": settings["n_fractions"],
        "setup_grid_order": settings["setup_grid_order"],
        "range_grid_order": settings["range_grid_order"],
    }
    for name, value in positive_integers.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{label}: {name} must be a positive integer.")
    positive_values = {
        "sigma_systematic_setup_mm": settings["sigma_systematic_setup_mm"],
        "sigma_random_setup_mm": settings["sigma_random_setup_mm"],
        "sigma_range_percent": settings["sigma_range_percent"],
        "setup_grid_radius_sigmas": settings["setup_grid_radius_sigmas"],
        "range_grid_radius_sigmas": settings["range_grid_radius_sigmas"],
        "npy_value_scale": settings["npy_value_scale"],
    }
    for name, value in positive_values.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{label}: {name} must be finite and positive.")
    if settings["voi_evaluations"] is None:
        raise ValueError(f"{label}: voi_evaluations must be defined.")
    allowed_metrics = {
        "volume", "dx", "dxxcc", "basic", "homogeneity", "vx", "vx_rx",
        "hi_rx", "ci",
    }
    voi_evaluations = PATIENT_SETTINGS["voi_evaluations"]
    if not voi_evaluations:
        raise ValueError(f"{PATIENT_SETTINGS['patient_folder']}: no VOIs configured.")
    for index, settings in enumerate(voi_evaluations, start=1):
        label = f"{PATIENT_SETTINGS['patient_folder']} VOI[{index}]"
        if not isinstance(settings, dict) or not isinstance(
                settings.get("structure"), str) or not settings["structure"].strip():
            raise ValueError(f"{label}: structure must be a non-empty ROI name.")
        for key in ("add_structures", "subtract_structures"):
            extra = settings.get(key)
            if extra is None:
                continue
            if not isinstance(extra, (list, tuple)) or not extra:
                raise ValueError(f"{label}: {key} must be a non-empty list of "
                                 "ROI names, or omitted entirely.")
            for item in extra:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"{label}: {key} entries must be non-empty "
                                     "ROI names.")
            if len({item.upper() for item in extra}) != len(extra):
                raise ValueError(f"{label}: {key} contains duplicate names.")
        add_set = {item.upper() for item in settings.get("add_structures") or []}
        subtract_set = {
            item.upper() for item in settings.get("subtract_structures") or []}
        if add_set & subtract_set:
            raise ValueError(f"{label}: a structure cannot be both added and "
                             f"subtracted: {sorted(add_set & subtract_set)}.")
        if settings["structure"].upper() in add_set | subtract_set:
            raise ValueError(f"{label}: structure cannot also appear in "
                             "add_structures or subtract_structures.")
        selected = settings.get("metrics", [])
        if not isinstance(selected, list) or not selected:
            raise ValueError(f"{label}: metrics must be a non-empty list.")
        selected = set(selected)
        unknown = selected - allowed_metrics
        if unknown:
            raise ValueError(f"{label}: unknown metric groups {sorted(unknown)}.")
        if len(settings["metrics"]) != len(selected):
            raise ValueError(f"{label}: metrics contains duplicate groups.")
        parameter_rules = {
            "dx": ("dx_percent_volumes", 0.0, 100.0, False),
            "dxxcc": ("dx_absolute_volumes_cc", 0.0, np.inf, False),
            "vx": ("vx_doses_gy", 0.0, np.inf, True),
            "vx_rx": ("vx_rx_percents", 0.0, np.inf, True),
        }
        for group, (parameter, lower, upper, include_lower) in parameter_rules.items():
            if group not in selected:
                continue
            values = settings.get(parameter)
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(f"{label}: {parameter} must be a non-empty list.")
            for value in values:
                lower_ok = value >= lower if include_lower else value > lower
                if not np.isfinite(value) or not lower_ok or value > upper:
                    raise ValueError(f"{label}: invalid {parameter} value {value}.")
        if selected & {"vx_rx", "hi_rx", "ci"}:
            prescription = settings.get("prescription_gy")
            if (prescription is None or not np.isfinite(prescription)
                    or prescription <= 0):
                raise ValueError(f"{label}: positive prescription_gy is required "
                                 "for vx_rx, hi_rx, or ci.")
        if "ci" in selected:
            if not settings.get("ci_reference_structure"):
                raise ValueError(f"{label}: ci_reference_structure is required for ci.")
            isodose = settings.get("ci_reference_isodose_percent")
            if isodose is None or not 0 < isodose <= 100:
                raise ValueError(f"{label}: ci_reference_isodose_percent must be "
                                 "in (0, 100].")
        thresholds = settings.get("failure_thresholds_percent_rx")
        if thresholds is not None:
            if not isinstance(thresholds, dict) or not thresholds:
                raise ValueError(f"{label}: failure_thresholds_percent_rx must be "
                                 "a non-empty dict of metric name -> thresholds.")
            available = set(expected_metric_names(settings))
            for metric_name, limits in thresholds.items():
                if not isinstance(metric_name, str) or not metric_name.strip():
                    raise ValueError(f"{label}: failure threshold keys must be "
                                     "metric names.")
                if metric_name not in available:
                    raise ValueError(
                        f"{label}: failure threshold metric '{metric_name}' is not "
                        f"produced by this VOI. Available metrics: "
                        f"{sorted(available)}.")
                if not isinstance(limits, (list, tuple)) or not limits:
                    raise ValueError(f"{label}: thresholds for '{metric_name}' must "
                                     "be a non-empty list of percentages.")
                for limit in limits:
                    if (not isinstance(limit, (int, float))
                            or isinstance(limit, bool)
                            or not np.isfinite(limit) or limit <= 0):
                        raise ValueError(f"{label}: invalid threshold {limit} for "
                                         f"'{metric_name}'; use positive percentages "
                                         "of the prescription dose.")
            prescription = settings.get("prescription_gy")
            if prescription is None or not np.isfinite(prescription) or prescription <= 0:
                raise ValueError(f"{label}: positive prescription_gy is required "
                                 "for failure_thresholds_percent_rx.")
    if any(not 0 < value < 100 for value in PROBABILISTIC_PERCENTILES):
        raise ValueError("PROBABILISTIC_PERCENTILES must be in (0, 100).")


def load_matching_rtss(dose_ds):
    """Load the configured or unique RTSS and check patient registration."""
    rtss_path = PATIENT_SETTINGS["rtss_path"]
    if rtss_path is None:
        geometry_folder = PATIENT_SETTINGS["geometry_folder"]
        candidates = sorted(geometry_folder.glob("RS*.dcm"))
        if len(candidates) > 1:
            # Prefer the RTSS referenced by the RT Plan linked to the RT Dose.
            plan_uid = next((item.ReferencedSOPInstanceUID
                             for item in dose_ds.get("ReferencedRTPlanSequence", [])), None)
            referenced_rtss_uids = set()
            for plan_path in geometry_folder.glob("RP*.dcm"):
                plan_ds = pydicom.dcmread(plan_path, stop_before_pixels=True)
                if plan_ds.SOPInstanceUID == plan_uid:
                    referenced_rtss_uids.update(
                        str(item.ReferencedSOPInstanceUID)
                        for item in plan_ds.get("ReferencedStructureSetSequence", []))
            if referenced_rtss_uids:
                candidates = [path for path in candidates
                              if pydicom.dcmread(path, stop_before_pixels=True)
                              .SOPInstanceUID in referenced_rtss_uids]
        if len(candidates) != 1:
            sys.exit(f"Set the patient's rtss_path; found {len(candidates)} RTSS candidates.")
        rtss_path = candidates[0]
    else:
        rtss_path = resolve_path(rtss_path)
        if not rtss_path.is_file():
            raise ValueError(f"Configured RT Structure Set not found: {rtss_path}")
    rtss_ds = pydicom.dcmread(rtss_path, stop_before_pixels=True)
    if getattr(rtss_ds, "Modality", "") != "RTSTRUCT":
        raise ValueError(f"Expected an RT Structure Set: {rtss_path}")
    for tag in ("PatientID", "StudyInstanceUID", "FrameOfReferenceUID"):
        if tag not in rtss_ds:
            raise ValueError(f"RT Structure Set is missing required tag {tag}.")
        if str(getattr(rtss_ds, tag)) != str(getattr(dose_ds, tag)):
            raise ValueError(f"RTSS/dose mismatch ({tag}).")
    referenced_frames = [
        str(frame.FrameOfReferenceUID)
        for frame in rtss_ds.get("ReferencedFrameOfReferenceSequence", [])
        if "FrameOfReferenceUID" in frame
    ]
    if referenced_frames and dose_ds.FrameOfReferenceUID not in referenced_frames:
        raise ValueError("The RTSS does not reference the dose frame of reference.")
    return rtss_ds


def select_structure(rtss_ds):
    """List ROIs, or resolve every configured VOI before evaluation."""
    structures = get_structures(rtss_ds)
    if LIST_STRUCTURES_ONLY:
        log("Structures (ROI number: name):")
        for number, item in structures.items():
            log(f"  {number}: {item['name']}")
    else:
        for settings in PATIENT_SETTINGS["voi_evaluations"]:
            match_structure(structures, settings["structure"])
            if "ci" in settings["metrics"]:
                match_structure(structures, settings["ci_reference_structure"])


def run_spe_evaluation(dose_inputs):
    """Run the complete sparse probabilistic evaluation workflow."""
    run_started = time.perf_counter()
    log("== 1. Load SPE dose-grid geometry ==")
    geometry_inputs = [PATIENT_SETTINGS["geometry_folder"]]
    log(f"Geometry source: {geometry_inputs[0]}")
    dose_ds = select_rtdose_grid(geometry_inputs, PATIENT_SETTINGS["rtdose_path"])
    shape = get_dose_shape(dose_ds)
    log(f"Reference: {dose_ds.SOPInstanceUID}; shape [z,y,x]: {shape}.")
    log(f"Origin: {list(dose_ds.ImagePositionPatient)} mm; "
        f"in-plane spacing: {list(dose_ds.PixelSpacing)} mm.")
    rtss_ds = load_matching_rtss(dose_ds)
    select_structure(rtss_ds)
    if LIST_STRUCTURES_ONLY:
        return

    log("\n== 2. Validate all scenario doses ==")
    scenarios, _, _ = load_spe_scenarios(dose_inputs, shape)

    log("\n== 3. Sample and map fraction errors ==")
    settings = PATIENT_SETTINGS
    rng = np.random.default_rng(settings["random_seed"])
    scenario_indices, sample_rows = map_spe_fractions(rng)
    log(f"Systematic setup SD: {settings['sigma_systematic_setup_mm']} mm per axis; "
        f"random setup SD: {settings['sigma_random_setup_mm']} mm per axis; "
        f"range SD: {settings['sigma_range_percent']}%.")
    log(f"Fixed seed: {settings['random_seed']}; course fraction count: "
        f"{settings['n_fractions']}.")

    log("\n== 4. Reconstruct VOIs and evaluate complete courses ==")
    prepared_rois = prepare_roi_evaluations(rtss_ds, dose_ds)
    metrics = accumulate_course_metrics(scenarios, scenario_indices, prepared_rois)
    log("  Summarizing course statistics...")
    summary = summarize_course_metrics(
        metrics, {name: settings for name, _, _, settings, _ in prepared_rois})
    log("\n== 5. Write result files ==")
    output_dir = PATIENT_SETTINGS["output_dir"]
    write_csv(output_dir / SPE_PLAN_QUALITY_CSV_FILENAME,
              plan_quality_rows(summary, prepared_rois),
              fieldnames=PLAN_QUALITY_COLUMNS)
    write_csv(output_dir / SPE_SUMMARY_CSV_FILENAME, summary)
    write_csv(output_dir / SPE_COURSE_CSV_FILENAME, metrics)
    write_csv(output_dir / SPE_COURSE_LONG_CSV_FILENAME,
              course_long_rows(metrics))
    write_csv(output_dir / SPE_SAMPLE_CSV_FILENAME, spe_sample_rows(sample_rows))
    write_csv(output_dir / SPE_RUN_SETTINGS_CSV_FILENAME,
              run_settings_rows(dose_inputs, dose_ds, rtss_ds, len(scenarios)),
              fieldnames=["Parameter", "Value"])
    log("\n== 6. Probabilistic summary ==")
    for name, _, _, _, _ in prepared_rois:
        for metric in ("D98_Gy", "D95_Gy", "D2_Gy", "Dmean_Gy"):
            row = next((item for item in summary
                        if item["Structure"] == name and item["Metric"] == metric), None)
            if row is not None:
                log(f"  {name} | {metric}: P10={row['P10']:.6g}, "
                    f"P50={row['P50']:.6g}, P95={row['P95']:.6g} Gy RBE.")
    log(f"\nSPE evaluation finished in "
        f"{(time.perf_counter() - run_started) / 60:.1f} min.")


def run_dicom_summation(dose_inputs):
    """Sum DICOM fraction doses and compute all configured VOI metrics."""
    log("== 1. Collect RT Dose files ==")
    files = find_rtdose_files(dose_inputs)
    log(f"Found {len(files)} fraction dose files.")
    log("\n== 2. Sum fraction doses ==")
    total, reference = sum_fractions(files)
    log(f"Cumulative dose range: {total.min():.3f} to {total.max():.3f} Gy.")

    log("\n== 3. Load structure set ==")
    rtss_ds = load_matching_rtss(reference)
    select_structure(rtss_ds)
    if LIST_STRUCTURES_ONLY:
        return

    log("\n== 4. Calculate selected VOI metrics ==")
    summed = build_summed_dataset(total, reference)
    prepared_rois = prepare_roi_evaluations(rtss_ds, summed)
    rows = []
    for name, mask, voxel_volume_cc, settings, reference_mask in prepared_rois:
        metrics = compute_metrics(
            total, mask, voxel_volume_cc, settings, reference_mask)
        row = {"Structure": name, "FractionCount": len(files), **metrics}
        rows.append(row)
        for key, value in row.items():
            log(f"  {name} | {key}: {format_csv_value(value)}")
    output_dir = PATIENT_SETTINGS["output_dir"]
    if SUMMED_DOSE_FILENAME:
        output = output_dir / SUMMED_DOSE_FILENAME
        output.parent.mkdir(parents=True, exist_ok=True)
        pydicom.dcmwrite(output, summed, write_like_original=False)
        log(f"Cumulative dose saved to: {output}")
    write_csv(output_dir / METRICS_CSV_FILENAME, rows)


def create_patient_settings(patient_folder):
    """Combine common defaults with one patient's independent overrides."""
    overrides = PATIENT_OVERRIDES.get(patient_folder.name, {})
    defaults = {
        "geometry_folder": patient_folder,
        "patient_folder": patient_folder.name,
        "output_dir": resolve_path(OUTPUT_ROOT) / patient_folder.name,
        "rtss_path": RTSS_PATH,
        "rtdose_path": RTDOSE_PATH,
        "npy_value_scale": NPY_VALUE_SCALE,
        "n_courses": N_COURSES,
        "n_fractions": N_FRACTIONS,
        "sigma_systematic_setup_mm": SIGMA_SYSTEMATIC_SETUP_MM,
        "sigma_random_setup_mm": SIGMA_RANDOM_SETUP_MM,
        "sigma_range_percent": SIGMA_RANGE_PERCENT,
        "setup_grid_order": SETUP_GRID_ORDER,
        "setup_grid_radius_sigmas": SETUP_GRID_RADIUS_SIGMAS,
        "range_grid_order": RANGE_GRID_ORDER,
        "range_grid_radius_sigmas": RANGE_GRID_RADIUS_SIGMAS,
        "random_seed": RANDOM_SEED,
        "voi_evaluations": VOI_EVALUATIONS,
        "distinct_scenarios": "",
    }
    allowed = set(defaults)
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"{patient_folder.name}: unknown overrides {sorted(unknown)}.")
    settings = {**defaults, **overrides}
    settings["voi_evaluations"] = copy.deepcopy(settings["voi_evaluations"])
    geometry_folder = Path(settings["geometry_folder"])
    settings["geometry_folder"] = (geometry_folder if geometry_folder.is_absolute()
                                   else resolve_path(geometry_folder))
    if not Path(settings["geometry_folder"]).is_dir():
        raise ValueError(f"{patient_folder.name}: geometry folder not found: "
                         f"{settings['geometry_folder']}")
    return settings


def main():
    """Evaluate every discovered patient and isolate per-patient failures."""
    global PATIENT_SETTINGS
    try:
        output_root = resolve_path(OUTPUT_ROOT)
        output_root.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        sys.exit(f"Batch configuration error: {exc}")
    # Mirror everything printed from here on. A run takes minutes, and the
    # record must survive a closed terminal, a cleared scrollback, or a crash.
    open_run_log(output_root / RUN_LOG_FILENAME)
    try:
        log(f"Run started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        try:
            patient_folders = discover_patient_folders()
        except (OSError, ValueError) as exc:
            log(f"Batch configuration error: {exc}")
            raise SystemExit(1) from exc
        log(f"Discovered {len(patient_folders)} patient folder(s) under "
            f"{resolve_path(PATIENT_ROOT)}.")
        run_patient_batch(patient_folders, output_root)
    finally:
        log(f"Run finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        close_run_log()


def run_patient_batch(patient_folders, output_root):
    """Loop over the patient folders, recording failures instead of aborting."""
    global PATIENT_SETTINGS
    batch_rows = []
    for index, folder in enumerate(patient_folders, start=1):
        log(f"\n{'=' * 78}\nPATIENT {index}/{len(patient_folders)}: "
            f"{folder.name}\n{'=' * 78}")
        start = time.perf_counter()
        PATIENT_SETTINGS = None  # Never report a previous patient's settings.
        try:
            PATIENT_SETTINGS = create_patient_settings(folder)
            validate_patient_configuration()
            if RUN_SPE_EVALUATION:
                run_spe_evaluation([folder])
            else:
                run_dicom_summation([folder])
            status = "SUCCESS"
            error = ""
        except SystemExit as exc:
            # Validation helpers use SystemExit for fatal patient-input errors;
            # record them here instead of terminating the remaining batch.
            status = "FAILED"
            error = str(exc)
            log(f"  [ERROR] Patient {folder.name} failed: {error}")
        except Exception as exc:  # noqa: BLE001 - one patient must not stop others
            # Unexpected errors are recorded with a traceback in the run log so
            # the batch still completes and the cause stays reviewable.
            status = "FAILED"
            error = f"{type(exc).__name__}: {exc}"
            log(f"  [ERROR] Patient {folder.name} failed: {error}")
            log(traceback.format_exc())
        elapsed = time.perf_counter() - start
        row = {"PatientFolder": folder.name, "Status": status,
               "Fractions": (PATIENT_SETTINGS["n_fractions"]
                             if PATIENT_SETTINGS is not None else ""),
               "Courses": (PATIENT_SETTINGS["n_courses"]
                           if PATIENT_SETTINGS is not None else ""),
               "DistinctScenarios": (PATIENT_SETTINGS["distinct_scenarios"]
                                     if PATIENT_SETTINGS is not None else ""),
               "ElapsedSeconds": elapsed, "Error": error}
        batch_rows.append(row)
        if not LIST_STRUCTURES_ONLY:
            try:
                write_csv(output_root / BATCH_SUMMARY_CSV_FILENAME, batch_rows)
            except OSError as exc:
                # A locked summary file must not abort the remaining patients.
                log(f"  [Warning] Batch summary not updated: {exc}")
    failed = sum(row["Status"] == "FAILED" for row in batch_rows)
    log(f"\nBatch finished: {len(batch_rows) - failed} succeeded, {failed} failed.")
    log(f"Batch summary: {output_root / BATCH_SUMMARY_CSV_FILENAME}")
    PATIENT_SETTINGS = None
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
