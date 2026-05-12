# GiomaIntelligence: AI-Powered Data Democratization

GiomaIntelligence is a sophisticated Python-based analytics ecosystem designed for Gioma's SP&A and Operations teams. It leverages Gemini (via LangChain/LangGraph) to provide natural language access to complex operational data through two primary modules: an interactive Conversational Bot and an Executive Insights Pipeline.

## ðŸ—ï¸ Architecture & Technology Stack

- **Core Engine:** Python 3.11 with `uv` for high-performance dependency management.
- **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph) for stateful, multi-node agentic workflows.
- **LLMs:** OpenAI `gpt-4o` (for heavy analysis and reporting) and `gpt-4o-mini` (for routing and formatting).
- **Data Processing:** `pandas` and `numpy` for data manipulation.
- **API Framework:** `fastapi` with SSE (Server-Sent Events) for real-time streaming of bot responses.
- **Observability:** Deeply integrated with [Langfuse](https://langfuse.com/) for tracing, cost analysis, and evaluation.
- **Report Generation:** `markdown`, `pdfkit`, and `wkhtmltopdf` for high-fidelity executive reports.

## ðŸ“ Project Structure

- `main.py`: Entry point for the FastAPI server (Bot interface).
- `src/api.py`: FastAPI routes, including streaming endpoints.
- `src/bot/`:
    - `agent.py`: LangGraph definition for the conversational bot (Router -> Mapper -> Analyst -> Responder).
    - `prompts.py`: Highly specialized prompts for data mapping and executive persona formatting ("GiomaBot").
    - `tools.py`: Helper functions for the analyst agent.
- `src/insights/`:
    - `main.py`: LangGraph definition for the automated strategic report pipeline (Generation -> Reflection).
    - `tools.py`: 15+ specialized analytical tools (Momentum, Risk Clusters, Monetization Gaps, etc.).
    - `prompts.py`: Personas for "Director of Strategy" (Generation) and "VP of Strategy" (Reflection/Audit).
- `src/core/`: Shared utilities, including Langfuse observability configuration.
- `data/`: Source CSVs (`df_metrics.csv`, `df_orders.csv`) and architectural diagrams.
- `static/`: Frontend assets for the bot's web interface.

## ðŸš€ Building and Running

### Prerequisites
- Python 3.11.4
- `uv` installed (`pip install uv`)
- `wkhtmltopdf` installed in the system for PDF generation.

### Setup
```bash
# Install dependencies
uv sync

# Configure environment
cp .env.example .env # Ensure OPENAI_API_KEY and LANGFUSE keys are set
```

### Execution
- **Run the Bot (Web UI):**
  ```bash
  uv run python main.py
  ```
  Access via `http://localhost:8080`.

- **Generate Strategic Report:**
  ```bash
  uv run python -m src.insights.main
  ```
  Output generated in `src/insights/Reporte_Estrategico_Gioma.pdf`.

## ðŸ› ï¸ Development Conventions

- **Persona-Driven Design:**
    - The **Bot** acts as a "Senior Data Analyst" (GiomaBot).
    - The **Insights Generator** acts as a "Director of Strategy".
    - The **Insights Auditor** acts as a "VP of Strategy".
- **Stateful Workflows:** Use LangGraph `StateGraph` for any new logic that requires multiple LLM steps or tool-calling loops.
- **Observability First:** Every new chain or agent must include `callbacks=[get_langfuse_handler()]` to ensure traceability.
- **Strict Data Mapping:** Do not let the LLM guess column names. Always use the `semantic_mapper_node` to translate natural language to the exact schema defined in `df_metrics.csv`.
- **Reporting Standards:** Reports must never have two consecutive tables without an intervening analytical paragraph. They must focus on "Root Cause" and "Actionable Tactics" rather than just describing data.
- **Type Safety:** Use `TypedDict` for LangGraph states and Pydantic models for API request/response validation.

## ðŸ“ TODOs & Future Improvements
- [ ] Add unit tests for `src/bot/agent.py` logic.
- [ ] Containerize the application using Docker (including `wkhtmltopdf`).
- [ ] Implement a database layer to replace static CSVs in `data/`.
- [ ] Expand `src/insights/tools.py` with more predictive/ML-based insights.

