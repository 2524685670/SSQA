"""Project-rooted defaults for generated evaluations; explicit CLI paths win.

Checkpoints, training journals and label shards retain their existing locations.
Evaluation JSON, per-item journals, locks and reports belong under artifacts/.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"


def evaluation_output(kind, filename, override=None):
    if override is not None:
        return Path(override).expanduser().resolve()
    return ARTIFACT_ROOT / "evaluations" / kind / filename


def allocation_output(max_batches, override=None):
    filename = ("allocation_eval_v3_full.json" if max_batches == 0
                else f"allocation_eval_v3_{max_batches}batches.json")
    return evaluation_output("importance", filename, override)


def transmission_output(args):
    """Choose a mode-specific destination without touching the filesystem."""
    if args.output is not None:
        return Path(args.output).expanduser().resolve()
    if args.reselect_stop_from:
        folder, filename = "calibration", "stop_calibration_quality_first.json"
    elif args.calibrate_stop:
        folder = "calibration"
        filename = "stop_calibration_actions.json" if args.separate_stop else "stop_calibration_fine.json"
    elif args.baselines_only:
        folder, filename = "transmission", "quantized_baselines.json"
    elif args.stop_calibration:
        folder = "transmission"
        stem = Path(args.stop_calibration).stem
        filenames = {
            "stop_calibration_quality_first": "protected_stop_quality_first_sweep.json",
            "stop_calibration_quality_snr10_loss0_upper": "protected_stop_quality_snr10_loss0_sweep.json",
            "stop_calibration_quality_snr20_loss03_extended": "protected_stop_quality_snr20_loss03_sweep.json",
        }
        if stem == "stop_calibration_quality_snr10_extended" and args.iid_losses.strip() == "0.3":
            filename = "protected_stop_quality_snr10_loss03_sweep.json"
        else:
            filename = filenames.get(stem, "protected_" + stem.replace("stop_calibration", "stop", 1) + "_sweep.json")
    else:
        folder, filename = "transmission", "protected_rate_sweep.json"
    if args.max_images is not None:
        # Debug pools cannot silently take the full-pool output's default path.
        return ARTIFACT_ROOT / folder / "smoke" / filename
    return ARTIFACT_ROOT / folder / filename
