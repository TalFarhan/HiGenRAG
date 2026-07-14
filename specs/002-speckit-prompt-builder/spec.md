# Feature Specification: SpecKit Prompt Builder (Streamlit Utility)

**Feature Branch**: `002-speckit-prompt-builder`  
**Created**: 2026-06-08  
**Updated**: 2026-06-08 (added dynamic dataset discovery and selection)  
**Status**: Draft  
**Input**: User description: "Define a Streamlit application that will serve as an internal utility tool to generate structured prompts for the SpecKit workflow (Specify, Plan, Implement). The app must safely read content from a local file named `comparison_report.md`, preview it in an Expander, expose 3 tabs (Specify, Plan, Implement) each with a task text input and a compile button that renders the final prompt in a copyable code block. The Specify tab injects the full report text as context; the Implement tab always appends the hard-coded rule 'Write ALL internal function comments in ENGLISH ONLY'."

**Update Input**: "Support dynamic dataset selection. Instead of a single static `comparison_report.md`, scan the local `output_100` directory for reports matching `output_100/{dataset}_output_100/{dataset}/comparison_report.md` (e.g. fiqa, hotpotqa, scifact, topiocqa). Add a dropdown to choose the active dataset; the Expander preview and the Specify prompt must dynamically load and inject the selected dataset's report. Define behavior when `output_100` is absent, empty, or a dataset folder is missing its report. Preserve the 3 workflow tabs, copy-safe code blocks, and the Implement rule injection."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Select a dataset and load its report (Priority: P1)

An internal team member opens the utility, sees a dropdown listing the datasets that have a report available under `output_100`, and selects one (e.g. fiqa, hotpotqa, scifact, topiocqa). The app immediately loads that dataset's `comparison_report.md`, so the preview and the Specify context reflect the chosen dataset. Switching the dropdown to another dataset re-loads the corresponding report.

**Why this priority**: Dynamic dataset selection is the headline capability of this update and is foundational to the Specify context story — the "active report" that everything else depends on is now chosen by the user rather than fixed. Without it, the tool cannot serve the multiple per-dataset reports that exist under `output_100`.

**Independent Test**: With at least one valid `output_100/{dataset}_output_100/{dataset}/comparison_report.md` present, launch the app, confirm the dropdown lists the discovered datasets, select one, and verify the preview shows that dataset's report content; switch to another dataset and verify the preview updates accordingly.

**Acceptance Scenarios**:

1. **Given** one or more datasets under `output_100` have a report at `output_100/{dataset}_output_100/{dataset}/comparison_report.md`, **When** the app loads, **Then** a dropdown (select box) lists each discovered dataset by name.
2. **Given** the dropdown is populated, **When** the user selects a dataset, **Then** the app loads that dataset's report and both the Expander preview and the Specify tab use that dataset's content as the active report.
3. **Given** a dataset is currently selected, **When** the user changes the selection to a different dataset, **Then** the preview and the Specify-injected context update to the newly selected dataset's report without requiring a manual restart.

---

### User Story 2 - Generate a Specify prompt with the selected dataset's report context (Priority: P1)

An internal team member, having chosen a dataset, types a short description of the feature or analysis task they want SpecKit to specify, clicks the compile button, and receives a complete, copyable prompt that embeds both their task and the full content of the **selected** dataset's report so Cursor has all the necessary context.

**Why this priority**: This is the core value of the tool — turning a free-text task plus the active dataset's report into a ready-to-paste, context-rich SpecKit "Specify" prompt. It is the only stage that requires dynamic context injection, making it the riskiest and most valuable slice.

**Independent Test**: Select a dataset with a valid report, enter a task in the Specify tab, click compile, and confirm the output code block contains both the user's task and the verbatim report text of the selected dataset in a clearly structured prompt that can be copied in one action.

**Acceptance Scenarios**:

1. **Given** a dataset with a valid report is selected and loaded, **When** the user enters a task in the Specify tab and clicks the compile button, **Then** a copyable code block appears containing a structured prompt that includes the user's task text and the full, unmodified report content of the selected dataset as context.
2. **Given** a report is loaded for the selected dataset, **When** the user expands the report preview Expander, **Then** the full report content is displayed for review without altering the generated prompt.
3. **Given** the user has not entered any task text, **When** they click the compile button in the Specify tab, **Then** the system shows a clear, non-blocking warning that a task description is required and does not produce a final prompt.

---

### User Story 3 - Generate a Plan prompt (Priority: P2)

A user switches to the Plan tab, enters the planning task they want SpecKit to address, clicks compile, and receives a copyable, well-structured "Plan" prompt scoped to that task.

**Why this priority**: The planning stage is the second step of the SpecKit workflow and reuses the same compile-and-copy interaction as Specify, but without report-context injection. It extends the tool's coverage of the workflow once the core (P1) mechanism works.

**Independent Test**: Open the Plan tab, enter a task, click compile, and confirm a copyable prompt is rendered that reflects the SpecKit "Plan" stage and contains the user's task.

**Acceptance Scenarios**:

1. **Given** the user is on the Plan tab, **When** they enter a task and click compile, **Then** a copyable code block with a Plan-stage prompt containing the user's task is displayed.
2. **Given** the Plan tab, **When** the user clicks compile with empty task text, **Then** a clear warning is shown and no final prompt is produced.

---

### User Story 4 - Generate an Implement prompt with the enforced English-comments rule (Priority: P2)

A user switches to the Implement tab, enters the implementation task, clicks compile, and receives a copyable "Implement" prompt that always contains the hard-coded rule "Write ALL internal function comments in ENGLISH ONLY", regardless of what the user typed.

**Why this priority**: This completes the three-stage workflow and enforces a non-negotiable coding standard automatically. It is equal in importance to Plan (P2) because it delivers the third workflow stage; its distinguishing requirement is the mandatory rule injection.

**Independent Test**: Open the Implement tab, enter any task (or none, then a valid one), click compile, and confirm the generated prompt contains the exact enforced rule string in addition to the user's task.

**Acceptance Scenarios**:

1. **Given** the user is on the Implement tab, **When** they enter a task and click compile, **Then** a copyable code block is produced that contains the user's task AND the exact rule text "Write ALL internal function comments in ENGLISH ONLY".
2. **Given** any task content (including content that contradicts the rule), **When** the Implement prompt is compiled, **Then** the enforced rule is still appended verbatim and is not removable through the task input.
3. **Given** the Implement tab, **When** the user clicks compile with empty task text, **Then** a clear warning is shown and no final prompt is produced.

---

### Edge Cases

- **`output_100` directory missing**: When the `output_100` directory does not exist, the app loads without crashing, shows a clear message that no datasets could be discovered and where it looked, leaves the dataset dropdown empty/disabled, and the Specify tab indicates no context will be injected. Plan and Implement tabs remain fully usable.
- **`output_100` exists but empty / no matching reports**: When the directory exists but contains no folder matching `output_100/{dataset}_output_100/{dataset}/comparison_report.md`, the app shows a clear "no datasets found" message, the dropdown is empty/disabled, and Specify notes no context is available. Plan and Implement remain usable.
- **Selected dataset folder missing its report**: When a dataset folder is discovered but its `comparison_report.md` is missing/empty/unreadable at selection time, the app shows a clear message for that dataset, the preview reflects the issue, and the Specify prompt notes that no context is available for the selected dataset rather than injecting blank content.
- **Partial availability**: When some datasets have a valid report and others do not, the dropdown SHOULD still allow the user to work with the available datasets; selecting an unavailable one yields the clear per-dataset message above without breaking the rest of the UI.
- **Missing file**: When the resolved `comparison_report.md` for the active dataset cannot be found at the expected location, the app loads without crashing, displays a clear, prominent message explaining the file is missing and where it is expected, and disables or degrades only the report-dependent behavior. The Specify tab indicates that no context will be injected (or is blocked from compiling) while Plan and Implement tabs remain fully usable.
- **Empty file**: When the file exists but is empty, the preview shows an explicit "report is empty" indication and the Specify prompt notes that no report context is available rather than injecting blank content silently.
- **Unreadable file (permissions/lock)**: When the file exists but cannot be read (e.g., permission denied or locked by another process), the app surfaces a clear error message and does not crash; the rest of the UI remains operational.
- **Encoding issues**: When the file contains non-UTF-8 or unusual characters, the app reads it defensively (without crashing) and preserves content as faithfully as possible in both preview and injected context.
- **Very large report**: When the report is large, the preview remains usable (e.g., scrollable within the Expander) and the generated prompt still includes the full content; the user is not silently truncated without indication.
- **Empty task input**: Clicking compile with no task text yields a clear validation warning and no final prompt, for every tab.
- **Whitespace-only task input**: Task input consisting only of spaces/newlines is treated as empty and triggers the same validation warning.
- **Report changes on disk**: The displayed/injected content reflects the file state as read by the app; the expected refresh behavior (on app rerun/reload) is defined so users understand when stale content might appear.
- **Special characters in task or report** (e.g., backticks, markdown fences): The generated prompt renders in a copyable code block without breaking the code block or corrupting the content.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST provide a single-page interactive web utility that runs locally as an internal tool.
- **FR-002**: The system MUST discover available datasets by scanning the local `output_100` directory for reports matching the path pattern `output_100/{dataset}_output_100/{dataset}/comparison_report.md`, deriving the dataset name from the matching folders (e.g., fiqa, hotpotqa, scifact, topiocqa).
- **FR-002a**: The system MUST provide a dropdown (select box) listing the discovered datasets so the user can choose which dataset's report is currently active.
- **FR-002b**: The system MUST treat the dataset chosen in the dropdown as the "active dataset" and load that dataset's `comparison_report.md` as the active report; changing the selection MUST switch the active report accordingly.
- **FR-003**: The system MUST read the active dataset's report file safely, handling the cases where the file is missing, empty, unreadable, or contains unusual encoding, without crashing the application.
- **FR-004**: When the active dataset's report is missing or unreadable, the system MUST display a clear, human-readable message identifying the problem and the expected file location.
- **FR-004a**: When the `output_100` directory does not exist or contains no matching reports, the system MUST display a clear "no datasets found" message, leave the dropdown empty/disabled, and remain operable (Plan and Implement tabs usable).
- **FR-005**: The system MUST provide a collapsible preview (Expander) that displays the full content of the active dataset's report for user review, updating when the selected dataset changes.
- **FR-006**: The system MUST present three distinct tabs corresponding to the SpecKit workflow stages: "Specify", "Plan", and "Implement".
- **FR-007**: Each tab MUST provide a text input field where the user enters their specific task description.
- **FR-008**: Each tab MUST provide a button that compiles the final prompt for that stage when activated.
- **FR-009**: Upon compilation, each tab MUST display the resulting prompt inside a copyable code block.
- **FR-010**: In the Specify tab, the compiled prompt MUST dynamically include the full text of the **selected dataset's** `comparison_report.md` as context so the downstream tool receives the active report's content.
- **FR-011**: In the Specify tab, when no valid report content is available for the selected dataset (or no dataset is available), the system MUST clearly indicate that no report context is being injected rather than embedding blank or placeholder content silently.
- **FR-012**: In the Implement tab, the compiled prompt MUST automatically append the exact, hard-coded rule text "Write ALL internal function comments in ENGLISH ONLY".
- **FR-013**: The enforced Implement rule MUST always be present in the compiled Implement prompt and MUST NOT be removable or overridable through the user's task input.
- **FR-014**: Each compiled prompt MUST incorporate the user's entered task text for that stage.
- **FR-015**: The system MUST validate that the task input is non-empty (ignoring whitespace) before producing a final prompt, and MUST show a clear warning and withhold the prompt when validation fails.
- **FR-016**: The system MUST render the generated prompt in a way that remains intact and copyable even when the task text or report content contains special characters such as backticks or markdown code fences.
- **FR-017**: The Plan and Implement tabs MUST remain fully functional even when the report file is missing or unreadable.
- **FR-018**: Each generated prompt MUST be structured and labeled for its specific stage (Specify / Plan / Implement) so the output is unambiguous about which workflow step it targets.

### Key Entities *(include if feature involves data)*

- **Dataset**: A named evaluation dataset (e.g., fiqa, hotpotqa, scifact, topiocqa) discovered under `output_100` via the path pattern `output_100/{dataset}_output_100/{dataset}/comparison_report.md`. Key attributes: dataset name, expected report path, report availability. One dataset is "active" at a time (chosen via the dropdown).
- **Comparison Report**: The active dataset's `comparison_report.md` document containing ablation results and evaluation metrics. Key attributes: existence/availability status, raw text content, emptiness state, owning dataset. Used as injected context for the Specify stage and shown in the preview.
- **Workflow Stage**: One of Specify, Plan, or Implement. Each stage has its own task input, its own prompt template/structure, and stage-specific injection rules (active report context for Specify; enforced English-comments rule for Implement).
- **Generated Prompt**: The compiled output for a given stage, composed of the stage template, the user's task text, and any stage-specific injected content (active report context or enforced rule). Presented as copyable text.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A user can select a dataset and produce a complete, copyable Specify prompt that includes both their task and the full report context of the selected dataset in under 30 seconds from opening the tool.
- **SC-002**: 100% of compiled Implement prompts contain the exact enforced rule "Write ALL internal function comments in ENGLISH ONLY", verified across arbitrary task inputs and any selected dataset.
- **SC-003**: The application launches and remains fully usable (Plan and Implement tabs operable, clear messaging shown) in 100% of cases where the active report is missing/empty/unreadable, where `output_100` is absent or empty, or where a selected dataset's report is missing — with no crash.
- **SC-004**: For every compiled prompt, the user can copy the full prompt content in a single action without manual selection or content corruption.
- **SC-005**: At least 95% of first-time internal users can select a dataset and generate a valid prompt for all three stages without external instructions, demonstrating that the dropdown + three-tab interaction is self-explanatory.
- **SC-006**: Compiling a prompt with empty or whitespace-only task input never produces a final prompt and always surfaces a clear warning (0% silent failures).
- **SC-007**: 100% of datasets that have a report matching the documented path pattern under `output_100` appear as selectable options in the dropdown, and selecting any one loads that dataset's report content within the preview and Specify context.

## Assumptions

- The tool is an internal utility intended for trusted team members; no authentication, multi-user, or access-control requirements are in scope.
- Datasets are discovered by scanning `output_100` for the documented path pattern `output_100/{dataset}_output_100/{dataset}/comparison_report.md`; the dataset name is derived from the matching folder names. Only `comparison_report.md` (markdown) is used as context; sibling files such as `comparison_report.json` are out of scope.
- Discovery scans the `output_100` directory located relative to the application's working/repository root; recursive search beyond the documented pattern is out of scope.
- When multiple datasets are available, the active dataset is whichever is currently chosen in the dropdown; the default selection (e.g., first discovered alphabetically) is an implementation detail.
- The generated prompts are intended to be copied and pasted by the user into Cursor/SpecKit; the tool itself does not call any external API or trigger the SpecKit commands directly.
- The report content is treated as plain text/markdown and injected verbatim; the tool does not parse, summarize, or transform the metrics within the report.
- Dataset discovery and report content are evaluated at app load / rerun and when the selection changes; live file-watching/auto-refresh of the directory is not required.
- Prompt templates for each stage follow the SpecKit conventions (Specify/Plan/Implement) and the exact wording of the templates is an implementation detail to be refined during planning, provided the required injected content and structure described here are present.
- Standard local desktop environment with the `output_100` directory accessible on the local filesystem.
