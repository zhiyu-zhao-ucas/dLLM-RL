import html
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omegaconf import OmegaConf

from train.utils import get_config


DEFAULT_WIDTH = 980
DEFAULT_HEIGHT = 380
DEFAULT_MARGIN = 56
DEFAULT_BAR_COLOR = "#1f5aa6"
DEFAULT_ALT_COLOR = "#d67b2d"
DEFAULT_GRID_COLOR = "#d7dde7"
DEFAULT_TEXT_COLOR = "#223044"
DEFAULT_BG_COLOR = "#ffffff"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def _quantile(sorted_values: List[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _analysis_prefix(config: Any) -> str:
    default_prefix = f"rb_analysis-step{config.experiment.current_epoch}"
    return str(OmegaConf.select(config, "analysis.output_prefix", default=default_prefix))


def _summary_path(config: Any, prefix: str) -> Path:
    override = OmegaConf.select(config, "visualization.summary_path", default=None)
    if override:
        return Path(str(override))
    return Path(config.experiment.project) / "temp_data" / f"{prefix}-summary.json"


def _detail_path(config: Any, prefix: str) -> Path:
    override = OmegaConf.select(config, "visualization.detail_path", default=None)
    if override:
        return Path(str(override))
    return Path(config.experiment.project) / "temp_data" / f"{prefix}.jsonl"


def _cross_path(config: Any, prefix: str) -> Path:
    override = OmegaConf.select(config, "visualization.cross_run_path", default=None)
    if override:
        return Path(str(override))
    return Path(config.experiment.project) / "temp_data" / f"{prefix}-cross_run.json"


def _output_dir(config: Any, prefix: str) -> Path:
    override = OmegaConf.select(config, "visualization.output_dir", default=None)
    if override:
        return Path(str(override))
    return Path(config.experiment.project) / "temp_data" / f"{prefix}-viz"


def _metric_mode(config: Any, summary: Dict[str, Any]) -> str:
    requested = OmegaConf.select(config, "visualization.metric_mode", default="sample_value_adv")
    available = list(summary.get("overall", {}).keys())
    if requested in available:
        return str(requested)
    if available:
        return available[0]
    raise ValueError("No metric modes available in summary")


def _max_tasks(config: Any) -> int:
    return max(3, int(OmegaConf.select(config, "visualization.max_tasks", default=12)))


def _hist_bins(config: Any) -> int:
    return max(10, int(OmegaConf.select(config, "visualization.hist_bins", default=36)))


def _format_number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}f}"


def _svg_text(x: float, y: float, text: str, *, anchor: str = "start", size: int = 12, weight: str = "400", fill: str = DEFAULT_TEXT_COLOR) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'font-family="ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">'
        f"{html.escape(text)}</text>"
    )


def _svg_rect(x: float, y: float, width: float, height: float, fill: str, *, rx: int = 0, opacity: float = 1.0, stroke: Optional[str] = None, stroke_width: float = 1.0) -> str:
    stroke_attr = ""
    if stroke is not None:
        stroke_attr = f' stroke="{stroke}" stroke-width="{stroke_width}"'
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(width, 0):.1f}" height="{max(height, 0):.1f}" '
        f'fill="{fill}" opacity="{opacity:.3f}" rx="{rx}"{stroke_attr}/>'
    )


def _svg_line(x1: float, y1: float, x2: float, y2: float, *, stroke: str = DEFAULT_GRID_COLOR, stroke_width: float = 1.0, dash: Optional[str] = None) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{stroke_width}"{dash_attr}/>'
    )


def _svg_circle(cx: float, cy: float, r: float, fill: str, *, opacity: float = 1.0) -> str:
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" opacity="{opacity:.3f}"/>'


def _svg_wrapper(content: str, width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> str:
    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img">'
        f'<rect width="{width}" height="{height}" fill="{DEFAULT_BG_COLOR}"/>'
        f"{content}</svg>"
    )


def _build_overall_mean_chart(summary: Dict[str, Any]) -> str:
    overall = summary["overall"]
    metric_modes = list(overall.keys())
    metrics = ["return_hat", "value_hat"]
    if "adv_hat" in next(iter(overall.values()))["plain"]:
        metrics.append("adv_hat")

    rows = []
    for metric_mode in metric_modes:
        for metric_name in metrics:
            plain = overall[metric_mode]["plain"].get(metric_name, {})
            rb = overall[metric_mode]["rb_aware"].get(metric_name, {})
            rows.append((f"{metric_mode}:{metric_name}", _safe_float(plain.get("mean")), _safe_float(rb.get("mean"))))

    if not rows:
        return _svg_wrapper(_svg_text(40, 40, "No overall metrics available"), height=120)

    width = DEFAULT_WIDTH
    row_h = 24
    height = max(220, 90 + len(rows) * row_h)
    margin_l = 220
    margin_r = 70
    margin_t = 40
    margin_b = 30
    plot_w = width - margin_l - margin_r

    max_abs = max(abs(v) for _, p, r in rows for v in (p, r))
    max_abs = max(max_abs, 1e-6)
    zero_x = margin_l + plot_w * 0.5
    scale = (plot_w * 0.45) / max_abs

    content = [
        _svg_text(24, 24, "Overall Mean Comparison", size=18, weight="600"),
        _svg_text(24, 44, "plain vs rb_aware mean for each metric", size=12, fill="#5d6b80"),
        _svg_line(zero_x, margin_t, zero_x, height - margin_b, stroke="#8ea0b8", stroke_width=1.5),
    ]

    for grid_v in [-max_abs, -max_abs / 2, 0.0, max_abs / 2, max_abs]:
        x = zero_x + grid_v * scale
        content.append(_svg_line(x, margin_t, x, height - margin_b, stroke=DEFAULT_GRID_COLOR, dash="4 4"))
        content.append(_svg_text(x, height - 10, _format_number(grid_v, 2), anchor="middle", size=11, fill="#65748b"))

    for idx, (label, plain_mean, rb_mean) in enumerate(rows):
        y = margin_t + 18 + idx * row_h
        content.append(_svg_text(margin_l - 10, y + 5, label, anchor="end", size=11))

        bar_h = 7
        plain_y = y - 6
        rb_y = y + 3
        plain_x = zero_x if plain_mean >= 0 else zero_x + plain_mean * scale
        rb_x = zero_x if rb_mean >= 0 else zero_x + rb_mean * scale
        content.append(_svg_rect(plain_x, plain_y, abs(plain_mean * scale), bar_h, DEFAULT_BAR_COLOR, rx=2))
        content.append(_svg_rect(rb_x, rb_y, abs(rb_mean * scale), bar_h, DEFAULT_ALT_COLOR, rx=2))

    legend_y = height - 18
    content.append(_svg_rect(24, legend_y - 10, 14, 8, DEFAULT_BAR_COLOR, rx=2))
    content.append(_svg_text(44, legend_y - 2, "plain", size=11))
    content.append(_svg_rect(110, legend_y - 10, 14, 8, DEFAULT_ALT_COLOR, rx=2))
    content.append(_svg_text(130, legend_y - 2, "rb_aware", size=11))
    return _svg_wrapper("".join(content), width=width, height=height)


def _build_delta_bar_chart(summary: Dict[str, Any], metric_mode: str) -> str:
    paired = summary.get("paired_deltas", {}).get(metric_mode, {})
    rows = []
    for metric_name in ("return_hat", "value_hat", "adv_hat"):
        if metric_name not in paired:
            continue
        rows.append(
            (
                metric_name,
                _safe_float(paired[metric_name]["delta"].get("mean")),
                _safe_float(paired[metric_name].get("mean_abs_delta", 0.0)),
                _safe_float(paired[metric_name].get("pearson", 0.0)),
            )
        )

    if not rows:
        return _svg_wrapper(_svg_text(40, 40, f"No paired deltas for {metric_mode}"), height=120)

    width = DEFAULT_WIDTH
    height = 260
    margin_l = 180
    margin_r = 80
    margin_t = 48
    margin_b = 40
    plot_w = width - margin_l - margin_r
    row_h = 48
    max_abs = max(max(abs(mean_delta), abs(mean_abs)) for _, mean_delta, mean_abs, _ in rows)
    max_abs = max(max_abs, 1e-6)
    zero_x = margin_l + plot_w * 0.5
    scale = (plot_w * 0.45) / max_abs

    content = [
        _svg_text(24, 24, f"Paired Delta Summary: {metric_mode}", size=18, weight="600"),
        _svg_text(24, 44, "mean delta and mean absolute delta for rb_aware - plain", size=12, fill="#5d6b80"),
        _svg_line(zero_x, margin_t, zero_x, height - margin_b, stroke="#8ea0b8", stroke_width=1.5),
    ]

    for grid_v in [-max_abs, -max_abs / 2, 0.0, max_abs / 2, max_abs]:
        x = zero_x + grid_v * scale
        content.append(_svg_line(x, margin_t, x, height - margin_b, stroke=DEFAULT_GRID_COLOR, dash="4 4"))
        content.append(_svg_text(x, height - 12, _format_number(grid_v, 2), anchor="middle", size=11, fill="#65748b"))

    for idx, (metric_name, mean_delta, mean_abs_delta, pearson) in enumerate(rows):
        y = margin_t + 22 + idx * row_h
        content.append(_svg_text(margin_l - 10, y + 4, metric_name, anchor="end", size=12))

        delta_x = zero_x if mean_delta >= 0 else zero_x + mean_delta * scale
        content.append(_svg_rect(delta_x, y - 10, abs(mean_delta * scale), 10, DEFAULT_ALT_COLOR, rx=2))
        abs_x = zero_x if mean_abs_delta >= 0 else zero_x + mean_abs_delta * scale
        content.append(_svg_rect(abs_x, y + 4, abs(mean_abs_delta * scale), 10, DEFAULT_BAR_COLOR, rx=2))
        content.append(_svg_text(width - 16, y + 3, f"r={_format_number(pearson, 3)}", anchor="end", size=11, fill="#5d6b80"))

    legend_y = height - 16
    content.append(_svg_rect(24, legend_y - 10, 14, 8, DEFAULT_ALT_COLOR, rx=2))
    content.append(_svg_text(44, legend_y - 2, "mean delta", size=11))
    content.append(_svg_rect(120, legend_y - 10, 14, 8, DEFAULT_BAR_COLOR, rx=2))
    content.append(_svg_text(140, legend_y - 2, "mean abs delta", size=11))
    return _svg_wrapper("".join(content), width=width, height=height)


def _build_task_delta_chart(summary: Dict[str, Any], metric_mode: str, max_tasks: int) -> str:
    rows = []
    for task in summary.get("task_summaries", []):
        plain = task["comparisons"].get(f"{metric_mode}:plain")
        rb = task["comparisons"].get(f"{metric_mode}:rb_aware")
        if not plain or not rb:
            continue
        plain_return = _safe_float(plain["return_hat"].get("mean"))
        rb_return = _safe_float(rb["return_hat"].get("mean"))
        delta = rb_return - plain_return
        rows.append((task["task_id"], delta, plain_return, rb_return, task.get("sample_count", 0)))

    rows.sort(key=lambda x: abs(x[1]), reverse=True)
    rows = rows[:max_tasks]
    if not rows:
        return _svg_wrapper(_svg_text(40, 40, f"No task deltas for {metric_mode}"), height=120)

    width = DEFAULT_WIDTH
    row_h = 28
    height = max(220, 90 + len(rows) * row_h)
    margin_l = 140
    margin_r = 90
    margin_t = 42
    margin_b = 36
    plot_w = width - margin_l - margin_r
    max_abs = max(abs(delta) for _, delta, _, _, _ in rows)
    max_abs = max(max_abs, 1e-6)
    zero_x = margin_l + plot_w * 0.5
    scale = (plot_w * 0.45) / max_abs

    content = [
        _svg_text(24, 24, f"Top Task Return Deltas: {metric_mode}", size=18, weight="600"),
        _svg_text(24, 42, "rb_aware mean return minus plain mean return", size=12, fill="#5d6b80"),
        _svg_line(zero_x, margin_t, zero_x, height - margin_b, stroke="#8ea0b8", stroke_width=1.5),
    ]
    for grid_v in [-max_abs, -max_abs / 2, 0.0, max_abs / 2, max_abs]:
        x = zero_x + grid_v * scale
        content.append(_svg_line(x, margin_t, x, height - margin_b, stroke=DEFAULT_GRID_COLOR, dash="4 4"))
        content.append(_svg_text(x, height - 10, _format_number(grid_v, 2), anchor="middle", size=11, fill="#65748b"))

    for idx, (task_id, delta, plain_return, rb_return, sample_count) in enumerate(rows):
        y = margin_t + 18 + idx * row_h
        content.append(_svg_text(margin_l - 8, y + 4, f"task {task_id}", anchor="end", size=11))
        x = zero_x if delta >= 0 else zero_x + delta * scale
        color = DEFAULT_ALT_COLOR if delta >= 0 else "#b13f3f"
        content.append(_svg_rect(x, y - 8, abs(delta * scale), 14, color, rx=2))
        content.append(
            _svg_text(
                width - 12,
                y + 4,
                f"delta={_format_number(delta, 3)}  plain={_format_number(plain_return, 3)}  rb={_format_number(rb_return, 3)}  n={sample_count}",
                anchor="end",
                size=10,
                fill="#556376",
            )
        )
    return _svg_wrapper("".join(content), width=width, height=height)


def _build_histogram_svg(title: str, values_a: List[float], values_b: List[float], label_a: str, label_b: str, bins: int) -> str:
    if not values_a and not values_b:
        return _svg_wrapper(_svg_text(40, 40, f"No values for {title}"), height=120)

    width = DEFAULT_WIDTH
    height = 320
    margin_l = 56
    margin_r = 24
    margin_t = 42
    margin_b = 42
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    all_values = values_a + values_b
    lo = min(all_values)
    hi = max(all_values)
    if math.isclose(lo, hi):
        lo -= 1.0
        hi += 1.0
    bin_w = (hi - lo) / bins
    counts_a = [0] * bins
    counts_b = [0] * bins

    def add_values(values: List[float], counts: List[int]) -> None:
        for value in values:
            idx = int((value - lo) / bin_w)
            if idx == bins:
                idx -= 1
            idx = min(max(idx, 0), bins - 1)
            counts[idx] += 1

    add_values(values_a, counts_a)
    add_values(values_b, counts_b)
    max_count = max(max(counts_a), max(counts_b), 1)

    content = [
        _svg_text(24, 22, title, size=18, weight="600"),
        _svg_text(24, 40, f"{label_a} vs {label_b}", size=12, fill="#5d6b80"),
        _svg_line(margin_l, margin_t + plot_h, margin_l + plot_w, margin_t + plot_h, stroke="#7f8ea3", stroke_width=1.5),
        _svg_line(margin_l, margin_t, margin_l, margin_t + plot_h, stroke="#7f8ea3", stroke_width=1.5),
    ]

    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = margin_t + plot_h * (1.0 - frac)
        count_v = max_count * frac
        content.append(_svg_line(margin_l, y, margin_l + plot_w, y, stroke=DEFAULT_GRID_COLOR, dash="4 4"))
        content.append(_svg_text(margin_l - 8, y + 4, str(int(round(count_v))), anchor="end", size=11, fill="#65748b"))

    bar_px = plot_w / bins
    for idx in range(bins):
        x = margin_l + idx * bar_px
        ha = (counts_a[idx] / max_count) * plot_h
        hb = (counts_b[idx] / max_count) * plot_h
        content.append(_svg_rect(x + 1, margin_t + plot_h - ha, max(bar_px - 2, 1), ha, DEFAULT_BAR_COLOR, opacity=0.45))
        content.append(_svg_rect(x + 1, margin_t + plot_h - hb, max(bar_px - 2, 1), hb, DEFAULT_ALT_COLOR, opacity=0.45))

    for frac in [0.0, 0.5, 1.0]:
        v = lo + (hi - lo) * frac
        x = margin_l + plot_w * frac
        content.append(_svg_text(x, height - 14, _format_number(v, 2), anchor="middle", size=11, fill="#65748b"))

    legend_y = 58
    content.append(_svg_rect(width - 180, legend_y - 10, 14, 8, DEFAULT_BAR_COLOR, opacity=0.55, rx=2))
    content.append(_svg_text(width - 160, legend_y - 2, label_a, size=11))
    content.append(_svg_rect(width - 92, legend_y - 10, 14, 8, DEFAULT_ALT_COLOR, opacity=0.55, rx=2))
    content.append(_svg_text(width - 72, legend_y - 2, label_b, size=11))
    return _svg_wrapper("".join(content), width=width, height=height)


def _build_scatter_svg(title: str, xs: List[float], ys: List[float], xlabel: str, ylabel: str) -> str:
    if not xs or not ys or len(xs) != len(ys):
        return _svg_wrapper(_svg_text(40, 40, f"No values for {title}"), height=120)

    width = DEFAULT_WIDTH
    height = 340
    margin_l = 64
    margin_r = 32
    margin_t = 42
    margin_b = 48
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    if math.isclose(min_x, max_x):
        min_x -= 1.0
        max_x += 1.0
    if math.isclose(min_y, max_y):
        min_y -= 1.0
        max_y += 1.0

    def map_x(v: float) -> float:
        return margin_l + ((v - min_x) / (max_x - min_x)) * plot_w

    def map_y(v: float) -> float:
        return margin_t + plot_h - ((v - min_y) / (max_y - min_y)) * plot_h

    content = [
        _svg_text(24, 22, title, size=18, weight="600"),
        _svg_line(margin_l, margin_t + plot_h, margin_l + plot_w, margin_t + plot_h, stroke="#7f8ea3", stroke_width=1.5),
        _svg_line(margin_l, margin_t, margin_l, margin_t + plot_h, stroke="#7f8ea3", stroke_width=1.5),
    ]

    if min_x <= 0.0 <= max_x:
        content.append(_svg_line(map_x(0.0), margin_t, map_x(0.0), margin_t + plot_h, stroke=DEFAULT_GRID_COLOR, dash="4 4"))
    if min_y <= 0.0 <= max_y:
        content.append(_svg_line(margin_l, map_y(0.0), margin_l + plot_w, map_y(0.0), stroke=DEFAULT_GRID_COLOR, dash="4 4"))

    for frac in [0.0, 0.5, 1.0]:
        xv = min_x + (max_x - min_x) * frac
        yv = min_y + (max_y - min_y) * frac
        content.append(_svg_text(margin_l + plot_w * frac, height - 14, _format_number(xv, 2), anchor="middle", size=11, fill="#65748b"))
        content.append(_svg_text(margin_l - 8, margin_t + plot_h - plot_h * frac + 4, _format_number(yv, 2), anchor="end", size=11, fill="#65748b"))

    for x, y in zip(xs, ys):
        content.append(_svg_circle(map_x(x), map_y(y), 3.0, DEFAULT_ALT_COLOR, opacity=0.45))

    content.append(_svg_text(width / 2, height - 4, xlabel, anchor="middle", size=12, fill="#556376"))
    content.append(_svg_text(18, height / 2, ylabel, anchor="middle", size=12, fill="#556376"))
    return _svg_wrapper("".join(content), width=width, height=height)


def _task_delta_rows(summary: Dict[str, Any], metric_mode: str, limit: int) -> List[Tuple[str, float, float, float, int]]:
    rows = []
    for task in summary.get("task_summaries", []):
        plain = task["comparisons"].get(f"{metric_mode}:plain")
        rb = task["comparisons"].get(f"{metric_mode}:rb_aware")
        if not plain or not rb:
            continue
        plain_return = _safe_float(plain["return_hat"].get("mean"))
        rb_return = _safe_float(rb["return_hat"].get("mean"))
        rows.append((task["task_id"], rb_return - plain_return, plain_return, rb_return, int(task.get("sample_count", 0))))
    rows.sort(key=lambda x: abs(x[1]), reverse=True)
    return rows[:limit]


def _paired_delta_values(records: List[Dict[str, Any]], metric_mode: str, field: str) -> Tuple[List[float], List[float], List[float]]:
    keyed: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for record in records:
        if record.get("metric_mode") != metric_mode:
            continue
        if not record.get("active_for_training"):
            continue
        key = (str(record["task_id"]), int(record["sample_index"]), int(record["token_pos"]))
        keyed.setdefault(key, {})[record["comparison_kind"]] = record

    plain_vals = []
    rb_vals = []
    deltas = []
    for bucket in keyed.values():
        plain = bucket.get("plain")
        rb = bucket.get("rb_aware")
        if not plain or not rb:
            continue
        plain_value = plain.get(field)
        rb_value = rb.get(field)
        if plain_value is None or rb_value is None:
            continue
        plain_vals.append(_safe_float(plain_value))
        rb_vals.append(_safe_float(rb_value))
        deltas.append(_safe_float(rb_value) - _safe_float(plain_value))
    return plain_vals, rb_vals, deltas


def _metadata_cards(summary: Dict[str, Any], cross_run: Optional[Dict[str, Any]]) -> str:
    meta = summary.get("metadata", {})
    cards = [
        ("Project", meta.get("project", "-")),
        ("Samples", str(meta.get("num_samples", "-"))),
        ("Tasks", str(meta.get("num_tasks", "-"))),
        ("Modes", ", ".join(meta.get("metric_modes", []))),
        ("Gamma / Lambda", f"{meta.get('gamma', '-')}/{meta.get('lam', '-')}"),
    ]
    if cross_run is not None:
        cards.append(("Cross-run", cross_run.get("status", "available")))

    parts = ['<div class="cards">']
    for title, value in cards:
        parts.append(
            '<div class="card">'
            f'<div class="card-title">{html.escape(str(title))}</div>'
            f'<div class="card-value">{html.escape(str(value))}</div>'
            '</div>'
        )
    parts.append("</div>")
    return "".join(parts)


def _summary_table(summary: Dict[str, Any], metric_mode: str) -> str:
    overall = summary["overall"].get(metric_mode, {})
    metrics = ["reward", "return_hat", "value_hat"]
    if "adv_hat" in overall.get("plain", {}):
        metrics.append("adv_hat")

    rows = [
        "<table><thead><tr><th>Metric</th><th>Plain Mean</th><th>RB Mean</th><th>Delta Mean</th><th>Mean Abs Delta</th><th>Pearson</th></tr></thead><tbody>"
    ]
    paired = summary.get("paired_deltas", {}).get(metric_mode, {})
    for metric_name in metrics:
        plain_mean = overall.get("plain", {}).get(metric_name, {}).get("mean")
        rb_mean = overall.get("rb_aware", {}).get(metric_name, {}).get("mean")
        delta_info = paired.get(metric_name, {})
        rows.append(
            "<tr>"
            f"<td>{html.escape(metric_name)}</td>"
            f"<td>{html.escape(_format_number(plain_mean, 5))}</td>"
            f"<td>{html.escape(_format_number(rb_mean, 5))}</td>"
            f"<td>{html.escape(_format_number(delta_info.get('delta', {}).get('mean'), 5))}</td>"
            f"<td>{html.escape(_format_number(delta_info.get('mean_abs_delta'), 5))}</td>"
            f"<td>{html.escape(_format_number(delta_info.get('pearson'), 4))}</td>"
            "</tr>"
        )
    rows.append("</tbody></table>")
    return "".join(rows)


def _cross_run_html(cross_run: Optional[Dict[str, Any]]) -> str:
    if not cross_run:
        return '<div class="note">No cross-run file was found.</div>'
    status = cross_run.get("status")
    if status == "skipped":
        return (
            '<div class="note">'
            f"<strong>Cross-run skipped.</strong> {html.escape(str(cross_run.get('reason', 'unknown reason')))}"
            "</div>"
        )

    coverage = cross_run.get("task_coverage", {})
    return (
        '<div class="note">'
        f"Cross-run available. matched={coverage.get('matched_task_count', 0)}, "
        f"primary_only={coverage.get('primary_only_task_count', 0)}, "
        f"compare_only={coverage.get('compare_only_task_count', 0)}"
        "</div>"
    )


def _page_html(
    summary: Dict[str, Any],
    records: List[Dict[str, Any]],
    cross_run: Optional[Dict[str, Any]],
    metric_mode: str,
    max_tasks: int,
    bins: int,
) -> str:
    plain_return, rb_return, delta_return = _paired_delta_values(records, metric_mode, "return_hat")
    plain_value, rb_value, delta_value = _paired_delta_values(records, metric_mode, "value_hat")
    plain_adv, rb_adv, delta_adv = _paired_delta_values(records, metric_mode, "adv_hat")

    task_rows = _task_delta_rows(summary, metric_mode, max_tasks)
    scatter_x = [row[2] for row in task_rows]
    scatter_y = [row[3] for row in task_rows]

    sections = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>",
        "<title>RB Analysis Visualization</title>",
        "<style>"
        "body{font-family:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f4f7fb;color:#223044;margin:0;padding:24px;}"
        "h1,h2{margin:0 0 12px 0;} h1{font-size:28px;} h2{font-size:20px;margin-top:28px;}"
        ".sub{color:#607086;margin-bottom:18px;}"
        ".cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:18px 0 28px 0;}"
        ".card{background:white;border:1px solid #dbe4ef;border-radius:14px;padding:14px 16px;box-shadow:0 8px 20px rgba(20,38,63,.05);}"
        ".card-title{font-size:12px;color:#6b7b91;text-transform:uppercase;letter-spacing:.04em;margin-bottom:6px;}"
        ".card-value{font-size:18px;font-weight:600;line-height:1.3;}"
        ".panel{background:white;border:1px solid #dbe4ef;border-radius:16px;padding:18px;margin:16px 0;box-shadow:0 10px 24px rgba(20,38,63,.05);overflow:auto;}"
        "table{border-collapse:collapse;width:100%;font-size:14px;} th,td{padding:10px 12px;border-bottom:1px solid #e7edf5;text-align:right;} th:first-child,td:first-child{text-align:left;}"
        "th{background:#f8fbff;color:#556376;font-weight:600;}"
        ".note{background:#fff7e8;border:1px solid #f3d7a4;color:#855c0c;border-radius:12px;padding:12px 14px;}"
        ".two{display:grid;grid-template-columns:1fr;gap:16px;}"
        "@media(min-width:1200px){.two{grid-template-columns:1fr 1fr;}}"
        "</style></head><body>",
        "<h1>RB Metric Comparison Dashboard</h1>",
        f"<div class='sub'>metric_mode = <strong>{html.escape(metric_mode)}</strong></div>",
        _metadata_cards(summary, cross_run),
        "<div class='panel'><h2>Summary Table</h2>",
        _summary_table(summary, metric_mode),
        "</div>",
        "<div class='panel'><h2>Cross-run Status</h2>",
        _cross_run_html(cross_run),
        "</div>",
        "<div class='panel'><h2>Overall Means</h2>",
        _build_overall_mean_chart(summary),
        "</div>",
        "<div class='panel'><h2>Paired Delta Overview</h2>",
        _build_delta_bar_chart(summary, metric_mode),
        "</div>",
        "<div class='two'>",
        "<div class='panel'><h2>Return Delta Histogram</h2>",
        _build_histogram_svg("Return Delta Distribution", delta_return, delta_value, "return delta", "value delta", bins),
        "</div>",
        "<div class='panel'><h2>Plain vs RB Return Scatter</h2>",
        _build_scatter_svg("Token-Level Return Scatter", plain_return, rb_return, "plain return", "rb_aware return"),
        "</div>",
        "</div>",
        "<div class='two'>",
        "<div class='panel'><h2>Task-Level Deltas</h2>",
        _build_task_delta_chart(summary, metric_mode, max_tasks),
        "</div>",
        "<div class='panel'><h2>Task Return Scatter</h2>",
        _build_scatter_svg("Task Mean Return", scatter_x, scatter_y, "plain task mean return", "rb_aware task mean return"),
        "</div>",
        "</div>",
    ]

    if plain_adv and rb_adv:
        sections.extend(
            [
                "<div class='two'>",
                "<div class='panel'><h2>Advantage Delta Histogram</h2>",
                _build_histogram_svg("Advantage Delta Distribution", delta_adv, delta_return, "adv delta", "return delta", bins),
                "</div>",
                "<div class='panel'><h2>Plain vs RB Advantage Scatter</h2>",
                _build_scatter_svg("Token-Level Advantage Scatter", plain_adv, rb_adv, "plain advantage", "rb_aware advantage"),
                "</div>",
                "</div>",
            ]
        )

    sections.append("</body></html>")
    return "".join(sections)


def main() -> None:
    config = get_config()
    prefix = _analysis_prefix(config)
    summary_path = _summary_path(config, prefix)
    detail_path = _detail_path(config, prefix)
    cross_path = _cross_path(config, prefix)
    output_dir = _output_dir(config, prefix)

    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")
    if not detail_path.exists():
        raise FileNotFoundError(f"Detail JSONL file not found: {detail_path}")

    summary = _read_json(summary_path)
    records = _read_jsonl(detail_path)
    cross_run = _read_json(cross_path) if cross_path.exists() else None

    metric_mode = _metric_mode(config, summary)
    max_tasks = _max_tasks(config)
    bins = _hist_bins(config)

    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard_path = output_dir / "index.html"
    dashboard_html = _page_html(
        summary=summary,
        records=records,
        cross_run=cross_run,
        metric_mode=metric_mode,
        max_tasks=max_tasks,
        bins=bins,
    )
    dashboard_path.write_text(dashboard_html, encoding="utf-8")

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "summary_path": str(summary_path),
                "detail_path": str(detail_path),
                "cross_run_path": str(cross_path) if cross_path.exists() else None,
                "metric_mode": metric_mode,
                "max_tasks": max_tasks,
                "hist_bins": bins,
                "num_records": len(records),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Wrote visualization dashboard to {dashboard_path}")
    print(f"Wrote visualization metadata to {metadata_path}")


if __name__ == "__main__":
    main()
