"""Generate Chapter 4 descriptive tables and SVG figures without third-party packages."""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "data" / "kaggle" / "kaggle_kenya_mobile_lending_credit_risk.csv"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

TARGET = "default"

CATEGORICAL_COLUMNS = ["employment_status", "county"]
DISCRETE_COLUMNS = ["previous_default", "num_active_digital_loans", "late_payments_12m"]
NUMERIC_COLUMNS = [
    "age",
    "monthly_income_kes",
    "income_volatility_index",
    "loan_amount_kes",
    "loan_to_income_ratio",
    "mobile_money_txn_count_30d",
    "wallet_balance_avg_kes",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_float(value: str) -> float:
    return float(value)


def parse_int(value: str) -> int:
    return int(float(value))


def load_dataset(path: Path) -> list[dict[str, object]]:
    rows = []
    for row in read_rows(path):
        parsed = dict(row)
        parsed["age"] = parse_int(row["age"])
        parsed["monthly_income_kes"] = parse_float(row["monthly_income_kes"])
        parsed["income_volatility_index"] = parse_float(row["income_volatility_index"])
        parsed["mobile_money_txn_count_30d"] = parse_int(row["mobile_money_txn_count_30d"])
        parsed["mobile_money_inflow_30d_kes"] = parse_float(row["mobile_money_inflow_30d_kes"])
        parsed["mobile_money_outflow_30d_kes"] = parse_float(row["mobile_money_outflow_30d_kes"])
        parsed["wallet_balance_avg_kes"] = parse_float(row["wallet_balance_avg_kes"])
        parsed["num_active_digital_loans"] = parse_int(row["num_active_digital_loans"])
        parsed["previous_loans_count"] = parse_int(row["previous_loans_count"])
        parsed["late_payments_12m"] = parse_int(row["late_payments_12m"])
        parsed["previous_default"] = parse_int(row["previous_default"])
        parsed["loan_amount_kes"] = parse_float(row["loan_amount_kes"])
        parsed["loan_tenure_days"] = parse_int(row["loan_tenure_days"])
        parsed["interest_rate_pct"] = parse_float(row["interest_rate_pct"])
        parsed["loan_to_income_ratio"] = parse_float(row["loan_to_income_ratio"])
        parsed["days_since_last_mobile_money_txn"] = parse_int(row["days_since_last_mobile_money_txn"])
        parsed[TARGET] = parse_int(row[TARGET])
        rows.append(parsed)
    return rows


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def pearson(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    x_mean = mean(x)
    y_mean = mean(y)
    num = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - x_mean) ** 2 for a in x))
    den_y = math.sqrt(sum((b - y_mean) ** 2 for b in y))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


def grouped_default_table(rows: list[dict[str, object]], column: str) -> list[dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row[column])].append(row)

    output = []
    for key in sorted(grouped.keys(), key=lambda value: (float(value) if value.replace(".", "", 1).isdigit() else value)):
        group_rows = grouped[key]
        total = len(group_rows)
        defaults = sum(int(r[TARGET]) for r in group_rows)
        output.append(
            {
                column: key,
                "default_count": defaults,
                "total_count": total,
                "default_rate": round(defaults / total if total else 0.0, 4),
            }
        )
    return output


def numeric_summary_by_default(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for default_value in [0, 1]:
        subset = [row for row in rows if int(row[TARGET]) == default_value]
        record = {TARGET: default_value}
        for column in NUMERIC_COLUMNS:
            values = [float(row[column]) for row in subset]
            record[f"{column}_mean"] = round(mean(values), 2)
            record[f"{column}_median"] = round(median(values), 2)
            record[f"{column}_std"] = round(stdev(values), 2)
        output.append(record)
    return output


def correlation_table(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    target_values = [int(row[TARGET]) for row in rows]
    output = []
    for column in NUMERIC_COLUMNS:
        values = [float(row[column]) for row in rows]
        output.append({"feature": column, "correlation_with_default": round(pearson(values, target_values), 4)})
    output.sort(key=lambda row: abs(row["correlation_with_default"]), reverse=True)
    return output


def quantiles(values: list[float]) -> tuple[float, float, float, float, float]:
    ordered = sorted(values)
    if not ordered:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    return (
        ordered[0],
        statistics.median(ordered[: len(ordered) // 2]) if len(ordered) > 1 else ordered[0],
        statistics.median(ordered),
        statistics.median(ordered[(len(ordered) + 1) // 2 :]) if len(ordered) > 1 else ordered[0],
        ordered[-1],
    )


def svg_text(x: float, y: float, text: str, size: int = 12, anchor: str = "start") -> str:
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-family="Arial, sans-serif">{escape(text)}</text>'


def save_bar_svg(table: list[dict[str, object]], label_field: str, output: Path, title: str) -> None:
    width = 1000
    row_height = 34
    top = 80
    height = top + row_height * max(1, len(table)) + 50
    left = 300
    right = 140
    bar_width = width - left - right
    max_rate = max((float(row["default_rate"]) for row in table), default=1.0)
    scale = bar_width / max(max_rate, 0.0001)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 34, title, size=20, anchor="middle"),
        svg_text(left, 58, "Category", size=12, anchor="start"),
        svg_text(width - right, 58, "Default rate", size=12, anchor="end"),
    ]

    for index, row in enumerate(table):
        y = top + index * row_height
        rate = float(row["default_rate"])
        label = str(row[label_field])
        parts.append(svg_text(16, y + 18, label, size=12))
        parts.append(f'<rect x="{left}" y="{y}" width="{rate * scale:.2f}" height="18" fill="#2563eb"/>')
        parts.append(svg_text(left + rate * scale + 8, y + 14, f"{rate:.4f}", size=11))

    parts.append("</svg>")
    output.write_text("\n".join(parts), encoding="utf-8")


def boxplot_svg(values_low: list[float], values_high: list[float], output: Path, title: str, ylabel: str) -> None:
    width = 700
    height = 460
    top = 80
    bottom = 360
    left = 100
    chart_height = bottom - top
    all_values = values_low + values_high
    min_value = min(all_values) if all_values else 0.0
    max_value = max(all_values) if all_values else 1.0
    if max_value == min_value:
        max_value += 1.0

    def y_scale(value: float) -> float:
        return bottom - ((value - min_value) / (max_value - min_value)) * chart_height

    def box(x_center: float, values: list[float], fill: str) -> list[str]:
        if not values:
            return []
        low, q1, med, q3, high = quantiles(values)
        width_box = 100
        half_box = width_box / 2
        x_left = x_center - half_box
        return [
            f'<line x1="{x_center}" y1="{y_scale(low):.2f}" x2="{x_center}" y2="{y_scale(q1):.2f}" stroke="black" stroke-width="2"/>',
            f'<line x1="{x_center}" y1="{y_scale(q3):.2f}" x2="{x_center}" y2="{y_scale(high):.2f}" stroke="black" stroke-width="2"/>',
            f'<rect x="{x_left}" y="{y_scale(q3):.2f}" width="{width_box}" height="{max(1, y_scale(q1) - y_scale(q3)):.2f}" fill="{fill}" fill-opacity="0.45" stroke="black"/>',
            f'<line x1="{x_left}" y1="{y_scale(med):.2f}" x2="{x_left + width_box}" y2="{y_scale(med):.2f}" stroke="black" stroke-width="2"/>',
            f'<line x1="{x_center - 40}" y1="{y_scale(low):.2f}" x2="{x_center + 40}" y2="{y_scale(low):.2f}" stroke="black" stroke-width="2"/>',
            f'<line x1="{x_center - 40}" y1="{y_scale(high):.2f}" x2="{x_center + 40}" y2="{y_scale(high):.2f}" stroke="black" stroke-width="2"/>',
        ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 34, title, size=20, anchor="middle"),
        svg_text(18, 250, ylabel, size=12),
        f'<line x1="{left}" y1="{bottom}" x2="{width - 80}" y2="{bottom}" stroke="black" stroke-width="1"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="black" stroke-width="1"/>',
        svg_text(230, 385, "Non-default", size=12, anchor="middle"),
        svg_text(470, 385, "Default", size=12, anchor="middle"),
    ]

    parts.extend(box(230, values_low, "#60a5fa"))
    parts.extend(box(470, values_high, "#f97316"))
    parts.append("</svg>")
    output.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    rows = load_dataset(SOURCE)

    overall = [
        {
            "rows": len(rows),
            "defaults": sum(int(row[TARGET]) for row in rows),
            "non_defaults": len(rows) - sum(int(row[TARGET]) for row in rows),
            "default_rate": round(sum(int(row[TARGET]) for row in rows) / len(rows), 4),
        }
    ]
    write_csv(TABLES_DIR / "kaggle_overall_default_rate.csv", overall, ["rows", "defaults", "non_defaults", "default_rate"])

    for column in CATEGORICAL_COLUMNS + DISCRETE_COLUMNS:
        table = grouped_default_table(rows, column)
        write_csv(TABLES_DIR / f"kaggle_default_by_{column}.csv", table, [column, "default_count", "total_count", "default_rate"])
        save_bar_svg(table, column, FIGURES_DIR / f"kaggle_default_by_{column}.svg", f"Default Rate by {column.replace('_', ' ').title()}")

    numeric_summary = numeric_summary_by_default(rows)
    write_csv(
        TABLES_DIR / "kaggle_numeric_summary_by_default.csv",
        numeric_summary,
        [TARGET]
        + [f"{column}_{stat}" for column in NUMERIC_COLUMNS for stat in ("mean", "median", "std")],
    )

    correlation = correlation_table(rows)
    write_csv(TABLES_DIR / "kaggle_correlation_with_default.csv", correlation, ["feature", "correlation_with_default"])

    for column in NUMERIC_COLUMNS:
        non_default = [float(row[column]) for row in rows if int(row[TARGET]) == 0]
        default = [float(row[column]) for row in rows if int(row[TARGET]) == 1]
        boxplot_svg(
            non_default,
            default,
            FIGURES_DIR / f"kaggle_{column}_by_default_boxplot.svg",
            f"{column.replace('_', ' ').title()} by Default Status",
            column.replace("_", " ").title(),
        )


if __name__ == "__main__":
    main()

