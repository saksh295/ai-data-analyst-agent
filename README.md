# 📊 AI-Powered Data Analyst Agent

An intelligent agent that lets you upload a CSV or Excel file and **ask questions in plain English**. Gemini decides
*which analysis to run*; Python/Pandas performs *every calculation*. Answers are grounded in your data, never guessed.

## Problem statement
Business users and students often have data in spreadsheets but lack the time or skills to explore it with code.
Generic chatbots can "sound right" while inventing numbers. This project combines an LLM's language understanding
with deterministic Pandas computation so results are accurate and verifiable.

## Objectives
- Let non-programmers explore datasets through natural language.
- Guarantee that every number comes from an executed Python calculation.
- Provide automated EDA, safe data cleaning with undo, charts and downloadable reports.
- Keep working (with built-in rules) when Gemini is unavailable.

## Features
| Area | What you get |
|---|---|
| Upload | CSV, XLSX, XLS; validation, size limit, auto date/number detection, preview, dtypes, missing info |
| EDA | Statistics, missing values, duplicates, unique counts, correlations, outliers (IQR / z-score / Isolation Forest), distributions |
| AI chat | Natural-language questions, follow-ups ("top 5 instead", "plot this"), tables and charts next to answers |
| Tools | 11 safe tools: summary, missing values, statistics, group-by, filter/sort, correlation, outliers, time series, charts, calculator, key insights |
| Charts | Bar, line, pie, histogram, scatter, box, correlation heatmap (Plotly) |
| Insights | Computed findings; wording is observational (no causation claims) |
| Cleaning | Missing values, duplicates, type conversion, rename, filter, outliers, drop columns - **preview, apply, undo, reset** |
| Reports | Cleaned CSV / Excel, PDF summary, insights as Markdown |
| Fallback | No key / quota exhausted → clear message + rule-based analysis |

## How the agent works (and why it is safe)
```
Question ─► Planner (Gemini → JSON {tool, params})  ──fails?──► rule-based router
                  │
                  ▼
        Validate tool name + parameters  (no eval/exec, unknown params dropped, columns resolved against the real schema)
                  │
                  ▼
        Pandas/NumPy/SciPy function computes the result  ─► table + chart + factual summary
                  │
                  ▼
        Explainer (Gemini rewrites the *computed* result in simple language; falls back to the factual summary)
```

### What is sent to Gemini
- **Planning:** your question, column names/types, value ranges, a few example category values (switch off in the sidebar) and your last few questions. **No data rows.**
- **Explaining:** the question plus the already-computed result (a sentence and at most 15 rows × 10 columns).
- **Never sent:** the full dataset or your API key (it stays in the Python backend; the browser never sees it).

## Technology stack
Python · Pandas · NumPy · SciPy · scikit-learn · Plotly · Matplotlib · Seaborn · Streamlit · Google Gemini (`google-genai`) · OpenPyXL/xlrd · fpdf2 · python-dotenv · Pytest

## Folder structure
```
ai-data-analyst-agent/
├── app.py                  Streamlit UI (all pages)
├── config.py               Settings from environment variables
├── agent/                  ai_agent.py (orchestration) · llm_client.py (Gemini) · prompts.py · tool_router.py (registry + rules)
├── tools/                  base · dataset · statistics · correlation · outlier · cleaning · visualization tools
├── data_processing/        data_loader · preprocessing · eda · sample_data
├── visualization/          charts.py (Plotly + Seaborn)
├── reports/                report_generator.py (CSV / Excel / PDF)
├── utils/                  logger · validators · session_manager
├── tests/                  pytest suite (runs offline, no API key)
├── sample_data/            sales_sample.csv + generator script
├── assets/                 screenshots
├── .streamlit/config.toml  theme
├── requirements.txt · .env.example · .gitignore · LICENSE · pytest.ini
```

## Installation (Windows, VS Code terminal - PowerShell)
```powershell
cd path\to\ai-data-analyst-agent
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```
If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
(In *Command Prompt* use `venv\Scripts\activate.bat`.)

## Gemini API configuration
1. Create a free key at <https://aistudio.google.com/apikey>.
2. Open `.env` and set `GEMINI_API_KEY=your_key`.
3. Optional: `GEMINI_MODEL`. The default `gemini-flash-latest` is an alias for Google's current Flash model. If the app reports "model not found", pick a current model name from Google AI Studio.

The sidebar shows **AI online/offline**. Without a key the app still works using built-in rules.

## Run
```powershell
streamlit run app.py
```
Opens at <http://localhost:8501>. Click **Load sample sales data** to try it immediately.

## Example questions
- What is the total revenue? · Which product generated the highest sales? · Show monthly sales trends
- Which region has the highest profit? · Are there any missing values? · Identify outliers
- Compare this year's sales with last year's · Summarize the key findings
- Follow-ups: *Show the top 3 instead* · *Plot this* · *Average revenue in North*

## Testing
```powershell
pytest -q
```
The suite (80 tests) covers CSV/Excel upload, missing values, duplicates, statistics, group-by, cleaning, charts, tool selection, invalid input, error handling, fake-Gemini fallback paths, PDF/CSV/Excel export and a full UI smoke test. It needs no API key or internet.

## Screenshots
Add images to `assets/` and link them here:
`![Dashboard](assets/dashboard.png)` · `![Chat](assets/chat.png)`

## Limitations
- Live Gemini calls need your own key; model names change over time (configurable).
- Single-user, in-memory sessions; datasets are not stored on disk. Large files (>50 MB by default) are rejected.
- The rule-based fallback understands common question patterns, not every phrasing.
- PDF text uses built-in Latin-1 fonts; unusual characters are replaced.
- Natural-language filters work best with the exact category values from your data.

## Future enhancements
Multi-sheet Excel selection · forecasting (scikit-learn) · SQL/database sources · multi-user auth · saving analysis sessions · Gemini function-calling mode.

## License
MIT - see `LICENSE`.
