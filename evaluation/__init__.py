"""Evaluation package for Stage 1 video/physics world benchmarks."""

from evaluation.stage1_eval import (
    BatchEvalSummary,
    ComparisonReport,
    SampleEvalResult,
    build_comparison_report,
    evaluate_batch,
    evaluate_sample,
    extract_video_motion_proxy,
    render_comparison_markdown,
    summarize_by_dataset_source,
)

__all__ = [
    "BatchEvalSummary",
    "ComparisonReport",
    "SampleEvalResult",
    "build_comparison_report",
    "evaluate_batch",
    "evaluate_sample",
    "extract_video_motion_proxy",
    "render_comparison_markdown",
    "summarize_by_dataset_source",
]
