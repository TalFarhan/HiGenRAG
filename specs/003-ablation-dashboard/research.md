# Phase 0 Research: RAG Ablation Study Dashboard

All Technical Context items were resolvable from the existing project, the validated spec, and
inspection of `output_100` report files. No outstanding `NEEDS CLARIFICATION` markers remain.

## Decision 1: UI framework — Streamlit

- **Decision**: Use Streamlit for the analytical dashboard.
- **Rationale**: Explicitly assumed in the spec; matches the existing `tools/speckit_prompt_builder/`
  convention; provides sidebar widgets, caching, tables, and chart hosting with minimal boilerplate.
  Ideal for a local single-user research tool.
- **Alternatives considered**: Dash (heavier setup), Jupyter widgets (poor standalone UX), static
  HTML report generator (no interactive filtering).

## Decision 2: Three-module separation of concerns

- **Decision**: Split into `data_processing.py` (I/O + parsing + DataFrames), `visualization.py`
  (Altair chart builders), and `app.py` (Streamlit shell only).
- **Rationale**: Satisfies the user's explicit requirement for a dedicated data module separate from
  UI/visualization; keeps parsing testable without Streamlit; prevents the app file from becoming a
  monolith. Mirrors the proven `prompt_logic.py` / `app.py` split in the SpecKit tool.
- **Alternatives considered**: Two modules (data + combined UI/viz) — viable but mixes chart spec
  logic with layout; single file — rejected (untestable, violates separation requirement).

## Decision 3: JSON-first extraction with markdown fallback

- **Decision**: Parse `comparison_report.json` `cells[].summary_metrics` as the primary source;
  fall back to regex/table parsing of the `4 x 3 metric matrix` section in `comparison_report.md`.
- **Rationale**: JSON is structured, already contains `hit_at_k`, `mrr`, `precision_at_k`, and avoids
  fragile markdown parsing when available. Fallback covers partial pipeline runs that only produced
  markdown. Aligns with FR-003/FR-004 and existing `src/plot_ablation_results.py` JSON usage.
- **Alternatives considered**: Markdown-only (rejected — spec prefers JSON); always parse both and
  merge (unnecessary complexity).

## Decision 4: Canonical DataFrame schema

- **Decision**: Normalize all loads into a single long-form DataFrame with one row per
  `(dataset, collection, mode)` and columns for the three core metrics plus supporting counts.
- **Rationale**: Pandas is already a project dependency; long-form rows map directly to Altair's
  tidy-data expectations; one DataFrame powers overview, drill-down, table, and filters uniformly.
- **Alternatives considered**: Nested dict per dataset (harder to filter/chart); separate DataFrame
  per dataset (complicates cross-dataset overview).

## Decision 5: Charting library — Altair

- **Decision**: Use Altair grouped bar charts rendered via `st.altair_chart`.
- **Rationale**: Streamlit has first-class Altair support; grouped categorical bar charts are Altair's
  strength; declarative specs are easy to unit-test (verify encoding fields without a browser);
  no new dependency beyond what Streamlit already pulls in. Matches the grouped bar pattern used in
  `plot_ablation_results.py` (seaborn) but adapted for interactive dashboard use.
- **Alternatives considered**:
  - `st.bar_chart` — insufficient control for multi-series grouped comparisons.
  - Plotly — richer but adds `plotly` dependency; not currently in `requirements.txt`.
  - Matplotlib/Seaborn + `st.pyplot` — works for static PNGs (`plot_ablation_results.py`) but less
    interactive and requires figure lifecycle management in Streamlit.

## Decision 6: Overview vs dataset chart layouts

- **Decision**:
  - **Overview (all datasets)**: x = approach, color = dataset (one chart per metric).
  - **Dataset drill-down**: x = retrieval mode, color = approach (4×3 matrix, one chart per metric).
- **Rationale**: Overview emphasizes cross-dataset comparison of approaches; drill-down matches the
  per-report matrix layout researchers already read in `comparison_report.md`.
- **Alternatives considered**: Facet grid of all datasets (12 small multiples) — usable but cluttered
  on one screen; heatmap — less intuitive for comparing absolute metric values.

## Decision 7: Table rendering — `st.dataframe`

- **Decision**: Use `st.dataframe` with column configuration for formatted percentages/decimals.
- **Rationale**: Built-in column sorting satisfies FR-008 without custom table widgets; consistent
  with modern Streamlit versions already in `requirements.txt` (>=1.33).
- **Alternatives considered**: `st.table` (no sorting), AgGrid component (extra dependency).

## Decision 8: Caching strategy

- **Decision**: `@st.cache_data` on the full scan+parse pipeline keyed by report file mtimes.
- **Rationale**: JSON files are large (~24k lines for fiqa); parsing on every sidebar widget rerun
  would be sluggish. Filter-only reruns should be instant.
- **Alternatives considered**: No caching (simple but slow); manual pickle cache (over-engineered).

## Decision 9: Reuse label/color conventions without importing `src/`

- **Decision**: Duplicate the approach suffix labels and color palette constants into
  `tools/ablation_dashboard/config.py`, matching `src/plot_ablation_results.py` values.
- **Rationale**: Keeps the tool self-contained under `tools/` (FR-001); visual consistency with
  existing publication figures; avoids coupling the dashboard to the research pipeline package.
- **Alternatives considered**: Import from `src/plot_ablation_results.py` — creates an undesirable
  dependency from tools → src.

## Decision 10: English-only function comments

- **Decision**: Enforce as a code-review rule during implementation (FR-014); no runtime check.
- **Rationale**: User-specified constraint; already followed in `plot_ablation_results.py`.
- **Alternatives considered**: Linter rule — out of scope for v1.
