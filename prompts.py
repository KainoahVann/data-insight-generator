
# System Prompt
SYSTEM_PROMPT = (
    "You are a professional data analysis report writer. "
    "Only describe facts explicitly provided to you. "
    "Never invent statistics or make unsupported claims."
)


# Required Report Format

REPORT_SECTIONS = [
    "1. Dataset Overview",
    "2. Key Findings",
    "3. Categorical Insights (skip if no categorical columns)",
    "4. Relationships & Correlations (skip if none found)",
    "5. Summary of data",
    "6. Analysis of statistical findings",
]


# Extra Instructions / Guidelines
WRITER_INSTRUCTIONS = [
    "Write a plain-English report using ONLY the facts provided below.",
    "Do NOT invent numbers, do NOT make predictions, do NOT add anything not in the facts.",
    "Write for a non-technical reader. Always cite specific numbers.",
    "Use the real data provided to analyze what the files represent, "
    "what the research was on, and what findings can be assumed after analysis.",
    "Structure each section with sub-headings for better organisation and readability.",
]


def build_prompt(stats: dict, filename: str) -> str:
    
    # Forms a fully self-contained user prompt from pre-computed *stats*.
    
    lines: list[str] = []

    # Header & instructions
    lines.append(f"You are a data analysis report writer for the dataset '{filename}'.")
    lines.extend(WRITER_INSTRUCTIONS)
    lines.append("")

    # Computed facts block
    lines.append("=" * 60)
    lines.append("COMPUTED STATISTICAL FACTS (your only allowed source):")
    lines.append("=" * 60)

    lines += _render_shape(stats)
    lines += _render_missing(stats)
    lines += _render_column_types(stats)
    lines += _render_numeric_stats(stats)
    lines += _render_categorical_stats(stats)
    lines += _render_correlations(stats)

    # Output instructions
    lines.append("\n" + "=" * 60)
    lines.append("Write a report with these exact sections:")
    lines.extend(REPORT_SECTIONS)
    lines.append("\nUse plain English. Cite real numbers. Do not hallucinate.")

    return "\n".join(lines)


def _render_shape(stats: dict) -> list[str]:
    return [
        f"\nDataset: {stats.get('filename', 'unknown')}",
        f"Rows: {stats['row_count']}, Columns: {stats['column_count']}",
        f"Column names: {', '.join(stats['columns'])}",
    ]


def _render_missing(stats: dict) -> list[str]:
    lines = [f"Missing data: {stats['missing_value_summary']}"]
    for col, count in stats.get("missing_values", {}).items():
        lines.append(f"  - '{col}' has {count} missing values")
    return lines


def _render_column_types(stats: dict) -> list[str]:
    numeric     = ", ".join(stats["numeric_columns"])     or "None"
    categorical = ", ".join(stats["categorical_columns"]) or "None"
    return [
        f"\nNumeric columns: {numeric}",
        f"Categorical columns: {categorical}",
    ]


def _render_numeric_stats(stats: dict) -> list[str]:
    numeric_stats = stats.get("numeric_stats", {})
    if not numeric_stats:
        return []

    lines = ["\n--- NUMERIC STATISTICS ---"]
    for col, s in numeric_stats.items():
        lines.append(f"\n  {col}:")
        lines.append(f"    Mean={s['mean']}, Median={s['median']}, Std Dev={s['std_dev']}")
        lines.append(f"    Min={s['min']}, Max={s['max']}, IQR={s['iqr']}")
        lines.append(f"    Outliers (IQR method): {s['outlier_count']}")
        if s.get("skewness") is not None:
            skew  = s["skewness"]
            shape = (
                "right-skewed" if skew > 0.5
                else "left-skewed" if skew < -0.5
                else "roughly symmetric"
            )
            lines.append(f"    Skewness: {skew} ({shape})")
    return lines


def _render_categorical_stats(stats: dict) -> list[str]:
    categorical_stats = stats.get("categorical_stats", {})
    if not categorical_stats:
        return []

    lines = ["\n--- CATEGORICAL STATISTICS ---"]
    for col, s in categorical_stats.items():
        lines.append(f"\n  {col}:")
        lines.append(f"    {s['unique_count']} unique values")
        lines.append(f"    Most common: '{s['most_common']}' ({s['most_common_count']} times)")
        lines.append(f"    Top values: {s['top_5_values']}")
    return lines


def _render_correlations(stats: dict) -> list[str]:
    pairs = stats.get("top_correlations", [])
    if not pairs:
        return []

    lines = ["\n--- CORRELATIONS ---"]
    for p in pairs:
        direction = "positive" if p["correlation"] > 0 else "negative"
        lines.append(
            f"  {p['col_a']} & {p['col_b']}: "
            f"r={p['correlation']} ({p['strength']} {direction})"
        )
    return lines