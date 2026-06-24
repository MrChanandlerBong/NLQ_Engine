"""
export_utils.py — CSV and DOCX export logic.

CSV:
  - Column headers from schema_enrichment.json (human-readable)
  - Raw DB values untouched
  - Question as comment row at top
  - ?raw=true → original DB column names

DOCX:
  - Section 1: Question + SQL (audit trail)
  - Section 2: LLM analysis based on Python-computed stats (optional)
  - Section 3: Full data table
  - ?analysis=true → extensive analysis via pandas + LLM narration

Design decisions:
  - Column renaming uses enrichment cache, NOT a fresh LLM call. Zero latency.
  - LLM never does math. Python computes stats, LLM narrates them.
  - Analysis is opt-in. Default export is fast — no LLM call.
  - DOCX uses python-docx, CSV uses built-in csv module.
"""

import csv
import io
import json
from pathlib import Path
from datetime import datetime

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    from docx import Document as DocxDocument
    from docx.shared import Inches, Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

#Enrichment Reading
    
ENRICHMENT_PATH = Path(__file__).parent.parent / "core" / "schema_enrichment.json"


def _load_enrichment() -> dict:
    """Load schema_enrichment.json. Returns empty dict if missing."""
    if not ENRICHMENT_PATH.exists():
        return {}
    try:
        with open(ENRICHMENT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _build_column_map(enrichment: dict) -> dict:
    """
    Build a flat map: raw_column_name → human_readable_name.

    Parses the enrichment descriptions to extract column meanings.
    Falls back to prettifying the raw name (underscores → spaces, title case).
    """
    col_map = {}
    for table_name, table_info in enrichment.items():
        if not isinstance(table_info, dict):
            continue

        desc = table_info.get("description", "") or str(table_info)

        # Parse "- column_name: what it means" lines from enrichment
        for line in desc.split("\n"):
            line = line.strip().lstrip("-").strip()
            if ":" in line:
                parts = line.split(":", 1)
                raw_col = parts[0].strip().lower()
                meaning = parts[1].strip()

                display = meaning.split(",")[0].split(".")[0].strip()
                if len(display) > 40:
                    display = display[:37] + "..."

                if raw_col and display:
                    col_map[raw_col] = display.title()

    return col_map


def rename_columns(columns: list[str], raw: bool = False) -> list[str]:
    """
    Given raw DB column names, return human-readable versions.
    If raw=True, return originals unchanged.
    """
    if raw:
        return columns

    enrichment = _load_enrichment()
    col_map = _build_column_map(enrichment)

    renamed = []
    for col in columns:
        if col.lower() in col_map:
            renamed.append(col_map[col.lower()])
        else:
            renamed.append(col.replace("_", " ").replace("-", " ").title())

    return renamed

def export_csv(question: str, result: list[dict], raw: bool = False) -> str:
    """
    Export query result as CSV string.

    Args:
        question: the original NL question (goes as comment row at top)
        result: list of dicts from run_query()
        raw: if True, use original DB column names

    Returns:
        CSV content as a string
    """
    if not result:
        return f"# Question: {question}\n# No results found.\n"

    raw_columns = list(result[0].keys())
    display_columns = rename_columns(raw_columns, raw=raw)

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([f"# Question: {question}"])
    writer.writerow([f"# Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])
    writer.writerow([])
    writer.writerow(display_columns)

    for row in result:
        writer.writerow([row.get(col, "") for col in raw_columns])

    return output.getvalue()


def compute_stats(result: list[dict]) -> str:
    """
    Run pandas analysis on the result set. Returns a plain text summary
    that gets fed to the LLM for narration.

    Computes:
      - Shape (rows × columns)
      - Numeric columns: mean, median, min, max, std, outlier count
      - Categorical columns: unique count, top 5 value counts
      - Missing values per column
      - General observations (all computed, no LLM guessing)
    """
    if not HAS_PANDAS:
        return _compute_stats_fallback(result)

    if not result:
        return "Empty result set. No data to analyse."

    df = pd.DataFrame(result)
    lines = []

    lines.append(f"SHAPE: {len(df)} rows × {len(df.columns)} columns")
    lines.append(f"COLUMNS: {', '.join(df.columns.tolist())}")
    lines.append("")

    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        lines.append("MISSING VALUES:")
        for col, count in missing_cols.items():
            pct = round(count / len(df) * 100, 1)
            lines.append(f"  {col}: {count} missing ({pct}%)")
        lines.append("")

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if numeric_cols:
        lines.append("NUMERIC COLUMN STATS:")
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            mean = round(series.mean(), 2)
            median = round(series.median(), 2)
            std = round(series.std(), 2) if len(series) > 1 else 0
            mn = series.min()
            mx = series.max()
            total = round(series.sum(), 2)

            lines.append(f"  {col}:")
            lines.append(f"    count={len(series)}, sum={total}, mean={mean}, median={median}, std={std}")
            lines.append(f"    min={mn}, max={mx}, range={round(mx - mn, 2)}")


            if len(series) >= 4:
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers = series[(series < lower) | (series > upper)]
                if len(outliers) > 0:
                    outlier_vals = outliers.tolist()[:5]
                    lines.append(f"    OUTLIERS: {len(outliers)} found — {outlier_vals}")
        lines.append("")

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in df.columns:
        if col not in numeric_cols and col not in cat_cols:
            cat_cols.append(col)

    if cat_cols:
        lines.append("CATEGORICAL COLUMN STATS:")
        for col in cat_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            unique = series.nunique()
            lines.append(f"  {col}:")
            lines.append(f"    unique values: {unique}")

            # Top 5 value counts
            top = series.value_counts().head(5)
            top_items = [f"{val} ({count})" for val, count in top.items()]
            lines.append(f"    top values: {', '.join(top_items)}")

            # Check for potential date strings
            sample = str(series.iloc[0]) if len(series) > 0 else ""
            if any(sep in sample for sep in ["-", "/", ":"]) and len(sample) >= 8:
                lines.append(f"    (looks like date/time values)")
        lines.append("")


    dupe_count = df.duplicated().sum()
    if dupe_count > 0:
        lines.append(f"DUPLICATES: {dupe_count} duplicate rows found")
        lines.append("")

    return "\n".join(lines)


def _compute_stats_fallback(result: list[dict]) -> str:
    """Basic stats without pandas. Fallback if pandas isn't installed."""
    if not result:
        return "Empty result set."

    lines = []
    lines.append(f"SHAPE: {len(result)} rows × {len(result[0])} columns")
    lines.append(f"COLUMNS: {', '.join(result[0].keys())}")

    for col in result[0].keys():
        values = [row.get(col) for row in result if row.get(col) is not None]
        numeric_vals = []
        for v in values:
            try:
                numeric_vals.append(float(v))
            except (ValueError, TypeError):
                pass

        if numeric_vals and len(numeric_vals) == len(values):
            total = sum(numeric_vals)
            mean = total / len(numeric_vals)
            mn = min(numeric_vals)
            mx = max(numeric_vals)
            lines.append(f"  {col}: count={len(numeric_vals)}, sum={round(total,2)}, mean={round(mean,2)}, min={mn}, max={mx}")
        else:
            unique = len(set(str(v) for v in values))
            lines.append(f"  {col}: {unique} unique values, {len(values)} non-null")

    return "\n".join(lines)


def build_analysis_prompt(question: str, sql: str, stats: str, result_preview: list[dict]) -> str:
   
    preview = result_preview[:15]

    prompt = f"""You are a data analyst writing a brief report section. You have been given:
1. A business question that was asked
2. The SQL query that answered it
3. Pre-computed statistics about the result (computed by Python — these numbers are CORRECT)
4. A sample of the actual data rows

Your job: write 3-6 sentences of clear, useful analysis. Focus on what matters to a business person.

RULES:
- TRUST the stats provided. Do not recount or recompute anything.
- Lead with the most important finding.
- Flag any outliers or anomalies mentioned in the stats.
- If the data looks like it has a trend (time-based), mention it.
- Be specific — use actual numbers from the stats.
- No filler. No "based on the data." No "in conclusion."
- Do not repeat the question back. Jump straight into findings.
- Keep it under 150 words.

QUESTION: {question}

SQL: {sql}

COMPUTED STATS:
{stats}

SAMPLE DATA (first {len(preview)} rows):
{json.dumps(preview, default=str, indent=2)}

ANALYSIS:"""

    return prompt

def export_docx(
    question: str,
    sql: str,
    result: list[dict],
    analysis_text: str = None,
    raw: bool = False,
) -> bytes:
    
    if not HAS_DOCX:
        raise ImportError("python-docx not installed. Run: pip install python-docx")

    doc = DocxDocument()

    import lxml.etree as etree
    settings = doc.settings.element
    zoom = settings.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}zoom')
    if zoom is not None:
        zoom.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}percent', '100')

    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(10)
    style.paragraph_format.space_after = Pt(4)

    title = doc.add_heading("Query Report", level=1)
    title.runs[0].font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    doc.add_heading("The Question", level=2)
    p = doc.add_paragraph(question)
    p.paragraph_format.space_after = Pt(8)

    # ── SQL ──
    doc.add_heading("LLM's SQL Query", level=2)
    sql_para = doc.add_paragraph()
    sql_run = sql_para.add_run(sql)
    sql_run.font.name = "Consolas"
    sql_run.font.size = Pt(9)
    sql_run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    sql_para.paragraph_format.space_after = Pt(12)

    if analysis_text:
        doc.add_heading("Analysis", level=2)
        p = doc.add_paragraph(analysis_text)
        p.paragraph_format.space_after = Pt(12)

    meta = doc.add_paragraph()
    meta_run = meta.add_run(
        f"Rows: {len(result)} · Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    meta_run.font.size = Pt(8)
    meta_run.font.color.rgb = RGBColor(0x99, 0x99, 0x99)
    meta.paragraph_format.space_after = Pt(8)

    if result:
        doc.add_heading("Data", level=2)

        raw_columns = list(result[0].keys())
        display_columns = rename_columns(raw_columns, raw=raw)

        rows_to_show = result[:100]
        overflow = len(result) > 100

        table = doc.add_table(rows=1 + len(rows_to_show), cols=len(raw_columns))
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        for i, col_name in enumerate(display_columns):
            cell = table.rows[0].cells[i]
            cell.text = str(col_name)
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.bold = True
                    run.font.size = Pt(9)

        for row_idx, row_data in enumerate(rows_to_show):
            for col_idx, col_key in enumerate(raw_columns):
                cell = table.rows[row_idx + 1].cells[col_idx]
                val = row_data.get(col_key, "")
                cell.text = str(val) if val is not None else ""
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(9)

        if overflow:
            note = doc.add_paragraph()
            note_run = note.add_run(
                f"Showing first 100 of {len(result)} rows. Full dataset available via CSV export."
            )
            note_run.font.size = Pt(8)
            note_run.font.color.rgb = RGBColor(0x99, 0x99, 0x99)
            note_run.font.italic = True
    else:
        doc.add_paragraph("No results found for this query.")

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()
