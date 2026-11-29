#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


SERVERS = ("hbm_oracle", "instrumented_sglang_hicache", "lmcache")
LABELS = {
    "hbm_oracle": "HBM Oracle",
    "instrumented_sglang_hicache": "SGLang w/ Strata",
    "lmcache": "LMCache",
}
SHORT_LABELS = {
    "hbm_oracle": "Oracle",
    "instrumented_sglang_hicache": "Strata",
    "lmcache": "LMCache",
}
COLORS = {
    "hbm_oracle": "#202020",
    "instrumented_sglang_hicache": "#4C78A8",
    "lmcache": "#E45756",
}


@dataclass(frozen=True)
class Metric:
    field: str
    title: str
    ylabel: str
    unit: str
    decimals: int
    scale: float = 1.0
    higher_is_better: bool = False
    percentage: bool = False
    note: str = ""


METRICS = (
    Metric(
        "prefill_ms_median",
        "Prefill latency",
        "Median prefill latency (ms)",
        "ms",
        1,
        note="Lower is better. Values are medians across retained trials.",
    ),
    Metric(
        "computed_prefill_tokens_per_s_median",
        "Fully computed prefill throughput",
        "Median layer-0-through-L computed prefill throughput (tokens/s)",
        "tokens/s",
        0,
        higher_is_better=True,
        note="Higher is better. Values are medians across three retained trials.",
    ),
    Metric(
        "peak_reserved_bytes_median",
        "Peak read-buffer occupancy",
        "Median peak read-buffer occupancy (GiB)",
        "GiB",
        3,
        scale=1 / (1024**3),
        note=(
            "Lower consumes less HBM. Oracle is zero by definition because its required KV is "
            "classified as active resident state, not prefetched buffer state."
        ),
    ),
    Metric(
        "stall_ms_median",
        "Compute stall waiting for KV arrival",
        "Median measured KV-arrival stall (ms)",
        "ms",
        3,
        note="Lower is better. Oracle has no DRAM-to-HBM dependency and therefore zero KV-arrival stall.",
    ),
    Metric(
        "deadline_success_mean",
        "On-time KV delivery",
        "Trials with every layer ready on time (%)",
        "%",
        1,
        scale=100.0,
        higher_is_better=True,
        percentage=True,
        note=(
            "Higher is better. A trial succeeds only when every required layer's KV is ready by demand time; "
            "rates are based on three retained trials."
        ),
    ),
)


def load_points(path: Path) -> dict[tuple[str, int, int], dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["server"], int(row["B"]), int(row["K"])): row
        for row in rows
        if row.get("sweep") == "fast"
    }


def value(points: dict, metric: Metric, server: str, batch: int, k_value: int) -> float:
    return float(points[(server, batch, k_value)][metric.field]) * metric.scale


def format_value(number: float, metric: Metric, *, signed: bool = False) -> str:
    if metric.percentage:
        return f"{number:+.{metric.decimals}f} pp" if signed else f"{number:.{metric.decimals}f}%"
    prefix = "+" if signed else ""
    if metric.decimals == 0:
        return f"{number:{prefix},.0f}"
    return f"{number:{prefix},.{metric.decimals}f}"


def gap_text(system: float, oracle: float) -> str:
    if oracle == 0:
        return "n/a"
    return f"{100 * (system / oracle - 1):+.1f}%"


def make_chart(points: dict, metric: Metric, destination: Path) -> None:
    k_values = sorted({key[2] for key in points})
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.25), sharey=False)
    for axis, batch in zip(axes, (1, 4)):
        for server in SERVERS:
            y = [value(points, metric, server, batch, k_value) for k_value in k_values]
            axis.plot(
                k_values,
                y,
                marker="o",
                linewidth=2.1,
                markersize=5.5,
                color=COLORS[server],
                label=LABELS[server],
            )
        axis.set_xscale("log", base=2)
        axis.set_xticks(k_values, [str(k_value) for k_value in k_values])
        axis.set_xlabel("Reusable KV blocks per request (K)")
        axis.set_ylabel(metric.ylabel)
        axis.set_title(f"Batch size B = {batch}")
        axis.grid(alpha=0.25)
        axis.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(destination, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_table(points: dict, metric: Metric) -> Table:
    rows = [[
        "B", "K", "HBM Oracle", "SGLang w/ Strata", "Raw delta", "% gap",
        "LMCache", "Raw delta", "% gap",
    ]]
    k_values = sorted({key[2] for key in points})
    for batch in (1, 4):
        for k_value in k_values:
            oracle = value(points, metric, "hbm_oracle", batch, k_value)
            strata = value(points, metric, "instrumented_sglang_hicache", batch, k_value)
            lmcache = value(points, metric, "lmcache", batch, k_value)
            rows.append(
                [
                    str(batch),
                    f"{k_value:,}",
                    format_value(oracle, metric),
                    format_value(strata, metric),
                    format_value(strata - oracle, metric, signed=True),
                    gap_text(strata, oracle),
                    format_value(lmcache, metric),
                    format_value(lmcache - oracle, metric, signed=True),
                    gap_text(lmcache, oracle),
                ]
            )
    table = Table(
        rows,
        colWidths=[0.34 * inch, 0.56 * inch, 1.05 * inch, 1.22 * inch, 0.88 * inch,
                   0.70 * inch, 1.02 * inch, 0.88 * inch, 0.70 * inch],
        repeatRows=1,
        hAlign="CENTER",
    )
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#25344A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (1, -1), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 1), (-1, 4), colors.HexColor("#F8FAFC")),
        ("BACKGROUND", (0, 5), (-1, 8), colors.HexColor("#EDF2F7")),
        ("LINEABOVE", (0, 5), (-1, 5), 1.1, colors.HexColor("#64748B")),
        ("TEXTCOLOR", (3, 1), (5, -1), colors.HexColor("#2F5F91")),
        ("TEXTCOLOR", (6, 1), (8, -1), colors.HexColor("#B63F3D")),
    ]
    table.setStyle(TableStyle(style))
    return table


def footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.line(0.38 * inch, 0.27 * inch, 10.62 * inch, 0.27 * inch)
    canvas.setFont("Helvetica", 6.7)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.40 * inch, 0.13 * inch, "Compact RunPod signal study - fast K sweep - 3 retained trials per point")
    canvas.drawRightString(10.60 * inch, 0.13 * inch, f"Page {document.page}")
    canvas.restoreState()


def build_pdf(summary_csv: Path, output_pdf: Path, temp_dir: Path) -> None:
    points = load_points(summary_csv)
    expected = {(server, batch, k) for server in SERVERS for batch in (1, 4) for k in (256, 1024, 1536, 2046)}
    missing = expected - set(points)
    if missing:
        raise SystemExit(f"Missing expected compact-study points: {sorted(missing)}")

    temp_dir.mkdir(parents=True, exist_ok=True)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    charts = {}
    for metric in METRICS:
        chart = temp_dir / f"{metric.field}.png"
        make_chart(points, metric, chart)
        charts[metric.field] = chart

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MetricTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=18,
        textColor=colors.HexColor("#172033"),
        alignment=TA_LEFT,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=7.6,
        leading=9.3,
        textColor=colors.HexColor("#475569"),
        spaceAfter=3,
    )
    note_style = ParagraphStyle(
        "Note",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=7,
        leading=8.5,
        textColor=colors.HexColor("#475569"),
        borderColor=colors.HexColor("#CBD5E1"),
        borderWidth=0.5,
        borderPadding=5,
        backColor=colors.HexColor("#F8FAFC"),
    )

    document = SimpleDocTemplate(
        str(output_pdf),
        pagesize=landscape(letter),
        leftMargin=0.36 * inch,
        rightMargin=0.36 * inch,
        topMargin=0.30 * inch,
        bottomMargin=0.36 * inch,
        title="ASAP Prefetch Compact Signal Study",
        author="KV Cache Research",
        subject="HBM Oracle, SGLang w/ Strata, and LMCache comparison",
    )
    story = []
    for index, metric in enumerate(METRICS):
        if index:
            story.append(PageBreak())
        story.append(Paragraph(metric.title, title_style))
        story.append(
            Paragraph(
                "HBM Oracle vs. SGLang w/ Strata vs. LMCache. "
                "No variance bands are shown. The table reports each plotted value, its raw delta from Oracle, "
                "and <b>% gap = (system / Oracle - 1) x 100</b>.",
                subtitle_style,
            )
        )
        story.append(Image(str(charts[metric.field]), width=9.85 * inch, height=2.80 * inch))
        story.append(Spacer(1, 0.07 * inch))
        story.append(make_table(points, metric))
        story.append(Spacer(1, 0.09 * inch))
        story.append(Paragraph(metric.note, note_style))
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the compact ASAP prefetch PDF report.")
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("output_pdf", type=Path)
    parser.add_argument("--temp-dir", type=Path, default=Path("tmp/pdfs/asap_prefetch_report"))
    args = parser.parse_args()
    build_pdf(args.summary_csv, args.output_pdf, args.temp_dir)
    print(args.output_pdf)


if __name__ == "__main__":
    main()
