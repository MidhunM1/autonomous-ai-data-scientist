# Autonomous AI Data Scientist

Run start.cmd from the extracted project folder on Windows. It uses the existing .venv or creates one, installs requirements and starts Streamlit on localhost. On another platform, install requirements into a Python environment and run python -m streamlit run app.py --server.address localhost. Use only on a trusted personal machine.

## How to ask a question

**Live app:** https://autonomous-ai-data-scientist-midhun.streamlit.app/

**Figma design:** https://www.figma.com/design/attiRnDFkePUZjOxqTOdjI (illustrative data).

1. Sign in with email/password or try as a guest.
2. Start a new chat. Choose Gemini, Groq or Local analysis in Answer model. For public Gemini/Groq use, enter your own API key under Settings.
3. Attach a dataset with the plus button in the chat input, describe your goal, and send. No task, target column, or ML algorithm selection is needed.
4. The analysis runs in the background. The answer shows facts, visualizations, model evaluation if applicable, and PDF / ZIP / prediction downloads.
5. Ask a follow-up in the same conversation, attach replacement data, or select a different chat from the sidebar. Use Settings to rename; Delete chat removes the associated data and results.

Try these questions on the synthetic subscription data
- How many customers cancelled by plan?
- Why are customers cancelling? Which reasons were recorded?
- Predict churn and explain the result.
- How many customers with watch hours below 10 cancelled?
- What is the average monthly fee by plan?

Follow-ups like "What about by plan?" can reuse the last analysis plan on the same table. Local planning recognizes a limited English vocabulary. Use the actual field names for unfamiliar domains. Check the inferred scope before making decisions. The Answer model selector uses the selected Gemini or Groq for optional schema planning and evidence interpretation; Local analysis does not call an LLM. When a selected LLM is unavailable, deterministic analysis remains and the result identifies its planner. It sends the question, column names, types and cardinalities. A screenshot or PDF table goes in full to Gemini for transcription even when schema planning is off. Avoid confidential uploads. Verify extraction before relying on it. Local formats include CSV, TSV, delimited TXT, JSON records, JSONL, XLSX first sheet, Parquet and ZIP with class-labelled image folders. Image classification uses a coarse RGB baseline. The app does not interpret arbitrary files.

## Architecture and limits

- app.py and dashboard.py handle email accounts, chat conversations, attached datasets, background requests, visualizations and exports.
- intake.py imports user-provided data. questions.py validates constrained plans and applies scope. No generated code or SQL runs.
- engine.py coordinates 20 LangGraph stages (including a separate missing-data analysis node). Python tools perform the actual calculations. Only the optional planner and document extraction call a language model. The graph skips model work for descriptive requests. The UI hides intermediate agent activity and displays the completed evidence. These agents are specialized Python/LangGraph nodes, not 20 independent LLM calls.
- evidence.py computes totals, means, distributions and group comparisons. Subscription outcomes use explicit flags and statuses. The active flag alone cannot prove cancellation. Negative churn is not necessarily an active paid account. Known counts use an explicit denominator. Repeated customer snapshots use the latest recognizable timestamp when unambiguous. A limited monthly forecast uses a chronological holdout and compares baseline models.
- Numeric variables are grouped into quantiles when appropriate. Comparisons use Fisher exact tests, chi-square tests or Kruskal-Wallis tests with false discovery rate adjustment. Selected groups may differ because of confounding, chance or sample bias. Associations are not causal estimates. Recommendations are proposals to test.
- Training excludes exact duplicate rows, known IDs and obvious outcome leakage. Exclusion rules cannot detect every proxy. Missing numeric values use training medians. Categories use up to twelve training levels. The random 60/20/20 split is stratified for classification. Validation selects among a constant baseline, ridge, nonlinear random features, Extra Trees and eligible XGBoost candidates with up to three Optuna trials. K-means is selected by relative centroid separation. Held-out accuracy or RMSE measures the final supervised result. New predictions are distinct from fitted and test rows. Review errors before deployment. Permutation importance uses at most 1000 validation observations. Tree SHAP is available for binary and regression XGBoost winners.
- report.py renders a chart PDF. ZIP exports include source tables, a replay configuration, numerical evidence, applicable predictions, and the model and API when trained. Never share a raw export publicly. Run python engine.py inside an extracted result to replay. Dependency ranges may affect exact numbers.
- api.py serves an exported model on demand via python -m uvicorn api:app --host 127.0.0.1. POST a JSON array of rows to /predict. This local API is unauthenticated. Saved model input baselines detect large changes in incoming batches, not accuracy decay without labels.
- Local account data is stored in private/. It is not encrypted at rest. No unattended retraining, external data gathering, production monitoring or guarantees of autonomous decisions. Optional Supabase Auth supports verified email and recovery codes once configured; signed-in cloud accounts persist chats, datasets and complete experiment archives in private Supabase Storage.
- Run python -m pytest -q. Test fixtures are synthetic. test_ui.py exercises Streamlit interactions in a separate temporary directory.

## Public demonstration

Deploy public_app.py with Streamlit Community Cloud (Python 3.12 or 3.13). Guest workspaces are temporary and no sign-up is required. Gemini defaults to gemini-3.5-flash-lite; Groq uses the official Python SDK and openai/gpt-oss-20b. Both were live-tested. Users can supply their own Gemini/Groq key per session. An authenticated project owner can also use hosting-managed keys configured as private Streamlit secrets with MANAGED_PROVIDER_OWNER_ID (the verified Supabase user UUID). Guests and other authenticated users never receive the host keys. Do not paste confidential data. Temporary data may disappear after restart. Background work uses a bounded in-process queue; cancellation is cooperative at stage boundaries. Optional cloud authentication and persistence need SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY (or SUPABASE_ANON_KEY). Run supabase_setup.sql in the dedicated project and configure the public app as the Supabase Site URL. Verification and password reset accept either the original Supabase email link or an OTP; enable custom SMTP for email delivery to users outside the organization. If custom templates are available, include the six-digit token ({{ .Token }}). Guest workspaces remain temporary. Email delivery limits depend on the Supabase plan and SMTP setup. Cloud objects are capped at 25 MB; workspace restoration at 150 MB. Use a local export for larger runs. Never commit real credentials. Public app usage is for evaluation only, not a production data service.
