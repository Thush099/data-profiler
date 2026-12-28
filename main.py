"""CLI entry point for tabular data profiling, contract validation, and remediation."""

import argparse
import json
import logging
from pathlib import Path

from pandas.errors import EmptyDataError

from config import Config
from src.models import DataContract
from src.pipeline import DataQualityPipeline, PipelineOutput
from src.utils import (
    diff_profiles,
    format_profile_diff,
    format_report_summary,
    load_data,
    save_dataframe,
    save_report,
)


def _resolve_input_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    project_relative = Path(__file__).resolve().parent / raw_path
    if project_relative.exists():
        return project_relative
    return candidate


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Automated tabular data profiler, schema contract validator, and remediation planner."
    )
    parser.add_argument(
        "--input-data",
        default=Config().default_input_path,
        help="Path to input CSV file (default: data/sample_dirty.csv).",
    )
    parser.add_argument(
        "--contract",
        default=None,
        help="Optional path to declarative JSON DataContract file.",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Optional target column name to check for class imbalance and target leakage.",
    )
    parser.add_argument(
        "--output-report",
        default=None,
        help="Optional path to write full JSON profile and remediation report.",
    )
    parser.add_argument(
        "--compare",
        default=None,
        help=(
            "Optional path to a previously saved --output-report JSON; this run's "
            "report gains a 'profile_diff' section describing what changed since then."
        ),
    )
    parser.add_argument(
        "--clean-output",
        default=None,
        help="Optional path to write cleaned CSV after executing remediation actions.",
    )
    parser.add_argument(
        "--fail-on",
        choices=["none", "contract", "high", "any"],
        default="none",
        help=(
            "Exit non-zero to gate a pipeline: 'contract' fails on contract violations, "
            "'high' also fails on high-severity warnings, 'any' also fails on any warning. "
            "Default 'none' always exits 0."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional JSON file of threshold overrides "
            '(e.g. {"zscore_threshold": 2.5, "max_null_rate_warning": 0.1}). '
            "Omitted keys keep their defaults; unknown keys are rejected."
        ),
    )
    return parser


def exit_code_for(result: PipelineOutput, fail_on: str) -> int:
    """Map a pipeline result to a process exit code under the chosen gate.

    Returns 0 when the gate is satisfied and 1 when the run should fail the
    calling pipeline. ``fail_on`` must be one of ``none``, ``contract``,
    ``high``, or ``any``; unknown values raise ``ValueError`` so a typo cannot
    silently disable gating.
    """
    if fail_on not in {"none", "contract", "high", "any"}:
        raise ValueError(
            f"fail_on must be one of 'none', 'contract', 'high', 'any'; got {fail_on!r}"
        )
    if fail_on == "none":
        return 0

    report = result.contract_report
    if report is not None and not report.passed:
        return 1

    severities = [w.severity for w in result.profile.warnings]
    if fail_on == "contract":
        return 0
    if fail_on == "high":
        return 1 if any(sev == "high" for sev in severities) else 0
    return 1 if severities else 0


logger = logging.getLogger("data_profiler")


def main(argv: list[str] | None = None) -> int:
    """Run CLI profiling pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.config is not None:
        config_path = _resolve_input_path(args.config)
        if not config_path.is_file():
            parser.error(f"config file not found: {config_path}")
        try:
            config = Config.from_json_file(config_path)
        except (OSError, ValueError) as exc:
            parser.error(f"invalid --config '{config_path}': {exc}")
    else:
        config = Config()
    input_path = _resolve_input_path(args.input_data)
    if not input_path.is_file():
        parser.error(f"input data file not found: {input_path}")
    try:
        df = load_data(input_path)
    except EmptyDataError:
        parser.error(f"input data file is empty or has no columns: {input_path}")

    contract: DataContract | None = None
    if args.contract:
        contract_path = _resolve_input_path(args.contract)
        if not contract_path.is_file():
            parser.error(f"contract file not found: {contract_path}")
        try:
            contract = DataContract.from_json_file(contract_path)
        except ValueError as exc:
            parser.error(str(exc))

    pipeline = DataQualityPipeline(config=config)
    result = pipeline.run(
        df=df,
        contract=contract,
        target=args.target,
        execute_remediation=bool(args.clean_output),
    )
    report_dict = result.to_dict()

    if args.compare:
        compare_path = _resolve_input_path(args.compare)
        if not compare_path.is_file():
            parser.error(f"comparison report not found: {compare_path}")
        try:
            baseline = json.loads(compare_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read comparison report '{compare_path}': {exc}")
        if not isinstance(baseline, dict):
            parser.error(f"comparison report '{compare_path}' is not a JSON object")
        report_dict["profile_diff"] = diff_profiles(baseline, report_dict)

    print(
        format_report_summary(
            profile_dict=report_dict["profile"],
            contract_dict=report_dict["contract_validation"],
            remediation_dict=report_dict["remediation_plan"],
        )
    )
    if "profile_diff" in report_dict:
        print("\n" + format_profile_diff(report_dict["profile_diff"]))

    if args.output_report:
        saved_report = save_report(report_dict, args.output_report)
        print(f"\nSaved JSON report to: {saved_report}")

    if args.clean_output and result.remediation_result is not None:
        cleaned_path = save_dataframe(result.remediation_result.cleaned_df, args.clean_output)
        print(
            f"Saved cleaned CSV ({result.remediation_result.rows_after} rows, "
            f"{result.remediation_result.rows_quarantined} quarantined) to: {cleaned_path}"
        )

    return exit_code_for(result, args.fail_on)


if __name__ == "__main__":
    raise SystemExit(main())
