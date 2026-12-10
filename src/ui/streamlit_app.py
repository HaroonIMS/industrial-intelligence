import json
import os
from datetime import datetime

import pandas as pd
import requests
import streamlit as st


# =========================================================
# CONFIGURATION
# =========================================================

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

st.set_page_config(
    page_title="Industrial Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "diagnostic_history" not in st.session_state:
    st.session_state.diagnostic_history = []

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"


# =========================================================
# THEME
# =========================================================

def apply_theme():
    if st.session_state.theme == "Dark":
        background = "#0B1220"
        panel = "#111C2E"
        text = "#E5EDF7"
        muted = "#94A3B8"
        border = "#263449"
        accent = "#38BDF8"
    else:
        background = "#F4F7FB"
        panel = "#FFFFFF"
        text = "#172033"
        muted = "#64748B"
        border = "#DCE4EF"
        accent = "#0284C7"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {background};
            color: {text};
        }}

        [data-testid="stSidebar"] {{
            background-color: {panel};
            border-right: 1px solid {border};
        }}

        [data-testid="stMetric"] {{
            background-color: {panel};
            border: 1px solid {border};
            padding: 16px;
            border-radius: 12px;
        }}

        [data-testid="stMetricLabel"] {{
            color: {muted};
        }}

        .main-title {{
            font-size: 2.15rem;
            font-weight: 750;
            letter-spacing: -0.8px;
            color: {text};
        }}

        .subtitle {{
            color: {muted};
            font-size: 0.95rem;
        }}

        .section-title {{
            font-size: 1.15rem;
            font-weight: 650;
            color: {text};
        }}

        .status-panel {{
            background-color: {panel};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 16px;
        }}

        .accent {{
            color: {accent};
            font-weight: 650;
        }}

        div[data-testid="stFileUploader"] {{
            border: 1px dashed {accent};
            border-radius: 12px;
            padding: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_theme()


# =========================================================
# API CLIENT
# =========================================================

def get_api_health():
    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5,
        )
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as error:
        return None, str(error)


def get_api_info():
    try:
        response = requests.get(
            f"{API_BASE_URL}/api/info",
            timeout=5,
        )
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as error:
        return None, str(error)


def submit_diagnostic(
    uploaded_file,
    include_investigation=False,
):
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/diagnose",
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/octet-stream",
                )
            },
            data={
                "include_investigation": str(
                    include_investigation
                ).lower()
            },
            timeout=900,
        )

        response.raise_for_status()
        return response.json(), None

    except requests.HTTPError:
        try:
            detail = response.json().get(
                "detail",
                response.text,
            )
        except ValueError:
            detail = response.text

        return None, (
            f"Backend returned HTTP {response.status_code}: {detail}"
        )

    except requests.Timeout:
        return None, (
            "The diagnostic request timed out. "
            "Check the backend and Ollama service."
        )

    except requests.RequestException as error:
        return None, f"Could not reach the diagnostic API: {error}"


# =========================================================
# PREDICTION AND REPORT COMPONENTS
# =========================================================

def render_model_predictions(result):
    predictions = result.get(
        "machine_learning_predictions",
        [],
    )

    if not isinstance(predictions, list) or not predictions:
        st.warning("No individual model predictions were returned.")
        return

    rows = []

    for prediction in predictions:
        rows.append({
            "Model family": prediction.get(
                "model_family",
                "Unknown",
            ),
            "Model": prediction.get(
                "model_name",
                "Unknown model",
            ),
            "Classification": prediction.get(
                "predicted_condition",
                "Unavailable",
            ),
        })

    prediction_frame = pd.DataFrame(rows)

    st.dataframe(
        prediction_frame,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Model classification comparison")

    chart_data = (
        prediction_frame
        .groupby("Classification")
        .size()
        .rename("Number of models")
        .to_frame()
    )

    st.bar_chart(
        chart_data,
        use_container_width=True,
    )

    st.caption(
        "This chart counts model classifications. "
        "It does not represent failure probability."
    )


def render_diagnostic(result):
    recording = result.get("recording", "Unknown recording")

    agreement = result.get(
        "machine_learning_agreement",
        {},
    )

    information = result.get(
        "recording_information",
        {},
    )

    explanation = result.get(
        "genai_explanation",
        {},
    )

    integrity = result.get(
        "integrity_checks",
        {},
    )

    counts = agreement.get(
        "prediction_counts",
        {},
    )

    normal_count = counts.get("Normal", 0)
    fault_count = counts.get("Outer-race fault", 0)
    total_models = agreement.get("models_evaluated", 0)

    st.markdown(f"### Diagnostic: `{recording}`")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Models evaluated",
        total_models,
    )

    col2.metric(
        "Accepted windows",
        information.get("accepted_windows", 0),
    )

    col3.metric(
        "Rejected windows",
        information.get("rejected_windows", 0),
    )

    duration = information.get("recording_duration_seconds")

    col4.metric(
        "Recording duration",
        f"{duration:.2f} s"
        if isinstance(duration, (int, float))
        else "N/A",
    )

    # -----------------------------------------------------
    # AGREEMENT
    # -----------------------------------------------------

    st.markdown("#### Overall model agreement")

    agreement_col1, agreement_col2 = st.columns(2)

    agreement_col1.metric(
        "Normal classifications",
        normal_count,
    )

    agreement_col2.metric(
        "Outer-race classifications",
        fault_count,
    )

    if agreement.get("unanimous") is True:

        if fault_count == total_models:
            st.warning(
                "All models classified this recording as "
                "Outer-race fault. This experimental classification "
                "does not confirm a physical defect."
            )

        elif normal_count == total_models:
            st.success(
                "All models classified this recording as Normal. "
                "This does not prove the equipment is free of faults."
            )

    else:
        st.warning(
            "The models disagree. No single model or majority "
            "is treated as confirmed truth."
        )

    # -----------------------------------------------------
    # INDIVIDUAL MODELS
    # -----------------------------------------------------

    st.markdown("#### Individual model results")

    render_model_predictions(result)


    # -----------------------------------------------------
    # GENAI EXPLANATION
    # -----------------------------------------------------

    st.markdown("#### Generative AI maintenance explanation")

    if explanation:

        explanation_provider = result.get(
            "explanation_provider",
            "Local Ollama",
        )

        if explanation_provider == "Local Ollama":
            st.markdown("##### AI-generated explanation")
        else:
            st.markdown("##### Deterministic Python fallback")

        st.caption(f"Explanation source: {explanation_provider}")

        st.info(
            explanation.get(
                "plain_language_explanation",
                "No explanation returned.",
            )
        )

        observations = explanation.get("observations", [])

        st.markdown("##### Explanation observations")

        if observations:
            for item in observations:
                st.markdown(f"- {item}")
        else:
            st.caption("No observations were returned.")

        recommendations = explanation.get(
            "recommended_inspection",
            [],
        )

        st.markdown("##### Recommended inspection")

        if recommendations:
            for item in recommendations:
                st.markdown(f"- {item}")
        else:
            st.caption("No inspection recommendations were returned.")

        limitations = explanation.get("limitations", [])

        with st.expander("GenAI limitations"):
            if limitations:
                for item in limitations:
                    st.markdown(f"- {item}")
            else:
                st.caption("No GenAI limitations were returned.")

        st.caption(
            "Generated by the local Ollama language model. "
            "The LLM explains diagnostic results but cannot "
            "change machine-learning predictions or "
            "Python-controlled inspection recommendations."
        )

    else:
        st.warning("No GenAI explanation was returned.")

    # -----------------------------------------------------
    # RETRIEVED PROJECT KNOWLEDGE
    # -----------------------------------------------------

    retrieved_knowledge = result.get("retrieved_knowledge", [])

    with st.expander("Retrieved project knowledge (RAG)"):

        st.caption(
            "Reference material retrieved from the project's "
            "curated maintenance knowledge collection. "
            "These documents describe research and evaluation "
            "limitations; they are not physical observations "
            "from the uploaded recording."
        )

        if retrieved_knowledge:

            for index, document in enumerate(
                retrieved_knowledge,
                start=1,
            ):
                st.markdown(
                    f"**{index}. {document.get('topic', 'Untitled topic')}**"
                )

                st.caption(
                    f"Document ID: {document.get('id', 'N/A')} | "
                    f"Source: {document.get('source', 'N/A')} | "
                    f"Section: {document.get('section', 'N/A')}"
                )

                st.write(document.get("content", ""))

                if index < len(retrieved_knowledge):
                    st.divider()

        else:
            st.caption(
                "No relevant project knowledge documents were retrieved."
            )

    # -----------------------------------------------------
    # CONTROLLED MAINTENANCE INVESTIGATION
    # -----------------------------------------------------

    render_maintenance_investigation(result)

    # -----------------------------------------------------
    # RECORDING INFORMATION
    # -----------------------------------------------------

    st.markdown("#### Recording processing information")

    with st.expander("Normalization and processing details"):

        st.write(
            "Normalization:",
            information.get("normalization", "Not supplied"),
        )

        st.write(
            "Candidate windows:",
            information.get("candidate_windows", "N/A"),
        )

        st.write(
            "Accepted windows:",
            information.get("accepted_windows", "N/A"),
        )

        st.write(
            "Rejected windows:",
            information.get("rejected_windows", "N/A"),
        )

    # -----------------------------------------------------
    # INTEGRITY CHECKS
    # -----------------------------------------------------

    st.markdown("#### Integrity checks")

    for check_name, check_value in integrity.items():

        passed = (
            check_value is True
            or check_value == "PASSED"
        )

        if passed:
            st.success(f"{check_name}: PASSED")
        else:
            st.error(f"{check_name}: {check_value}")

    if result.get("llm_can_change_prediction") is False:
        st.info(
            "The GenAI component cannot change machine-learning "
            "predictions. Python controls the classifications "
            "and inspection recommendations."
        )

    # -----------------------------------------------------
    # SYSTEM LIMITATIONS
    # -----------------------------------------------------

    limitations = result.get("limitations", [])

    if limitations:

        with st.expander("System limitations"):

            for item in limitations:
                st.write(f"• {item}")

    # -----------------------------------------------------
    # DOWNLOAD
    # -----------------------------------------------------

    st.download_button(
        label="Download diagnostic JSON",
        data=json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        file_name=(
            f"{recording.rsplit('.', 1)[0]}_diagnostic.json"
        ),
        mime="application/json",
        use_container_width=True,
    )


def render_maintenance_investigation(result):
    investigation = result.get("maintenance_investigation")

    if investigation is None:
        return

    st.divider()
    st.markdown("#### Controlled maintenance investigation")

    if not isinstance(investigation, dict):
        st.error(
            "The maintenance investigation response has an "
            "unexpected format."
        )
        return

    st.info(
        investigation.get(
            "investigation_summary",
            "No investigation summary was returned.",
        )
    )

    st.markdown("##### Supporting evidence")

    evidence = investigation.get("supporting_evidence", [])

    if evidence:
        for item in evidence:
            st.write(item)
    else:
        st.caption("No supporting evidence was returned.")

    st.markdown("##### Uncertainties")

    uncertainties = investigation.get("uncertainties", [])

    if uncertainties:
        for item in uncertainties:
            st.write(f"- {item}")
    else:
        st.caption("No uncertainties were returned.")

    st.markdown("##### Proposed inspection steps")

    inspection_steps = investigation.get(
        "proposed_inspection_steps",
        [],
    )

    if inspection_steps:
        for index, step in enumerate(inspection_steps, start=1):
            st.write(f"{index}. {step}")
    else:
        st.caption("No inspection steps were returned.")

    if investigation.get("human_approval_required") is True:
        st.warning(
            "Human approval is required before any proposed "
            "inspection or maintenance action. This report does "
            "not authorize or execute equipment operations."
        )
    else:
        st.error(
            "The investigation did not confirm the required "
            "human-approval safeguard. Do not treat its proposed "
            "steps as approved actions."
        )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## ⚙️ Industrial Intelligence")

    st.caption("Predictive maintenance research platform")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "New diagnosis",
            "Diagnostic history",
            "System information",
        ],
    )

    st.divider()

    st.markdown("### Appearance")

    st.selectbox(
        "Dashboard theme",
        ["Dark", "Light"],
        key="theme",
    )

    st.divider()

    st.caption("Backend endpoint")
    st.code(API_BASE_URL, language="text")

    health, health_error = get_api_health()

    if health:
        st.success("API connected")
    else:
        st.error("API unavailable")
        st.caption(health_error)


# =========================================================
# APPLICATION HEADER
# =========================================================

st.markdown(
    '<div class="main-title">Industrial Intelligence</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Experimental vibration-based bearing condition monitoring'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    st.markdown("## System overview")

    health, health_error = get_api_health()
    api_info, info_error = get_api_info()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Backend status",
        "Online" if health else "Offline",
    )

    col2.metric(
        "ML model families",
        len(api_info.get("supported_models", []))
        if api_info
        else 4,
    )

    col3.metric(
        "Supported format",
        ".mat",
    )

    if health:
        st.success("The diagnostic API is responding successfully.")

    else:
        st.error("The API is not reachable.")

        st.code(
            "uvicorn src.api.main:app --host 0.0.0.0 --port 8000",
            language="bash",
        )

    st.markdown("### Diagnostic workflow")

    workflow = [
        (
            "01",
            "Upload",
            "Provide a Paderborn MATLAB vibration recording.",
        ),
        (
            "02",
            "Preprocessing",
            "Extract and normalize vibration windows.",
        ),
        (
            "03",
            "Machine learning",
            "Evaluate the recording using four models.",
        ),
        (
            "04",
            "Agreement",
            "Compare individual model classifications.",
        ),
        (
            "05",
            "GenAI explanation",
            "Generate a plain-language explanation.",
        ),
        (
            "06",
            "Integrity",
            "Verify predictions and explanation boundaries.",
        ),
    ]

    for number, title, description in workflow:

        with st.container(border=True):

            left, right = st.columns([1, 8])

            left.markdown(f"### {number}")
            right.markdown(f"**{title}**")
            right.caption(description)

    st.markdown("### Recent diagnostic activity")

    history = st.session_state.diagnostic_history

    if history:

        st.dataframe(
            pd.DataFrame([
                {
                    "Recording": item["recording"],
                    "Time": item["time"],
                    "Status": item["status"],
                }
                for item in reversed(history[-10:])
            ]),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No diagnostics have been run in this session.")


# =========================================================
# NEW DIAGNOSIS
# =========================================================

elif page == "New diagnosis":

    st.markdown("## Run a new diagnostic")

    st.write(
        "Upload one MATLAB `.mat` vibration recording. "
        "The backend will perform the complete diagnostic workflow."
    )

    uploaded_file = st.file_uploader(
        "Choose a vibration recording",
        type=["mat"],
        help="Only MATLAB .mat recordings are supported.",
    )

    if uploaded_file:

        file_size_mb = uploaded_file.size / (1024 * 1024)

        col1, col2 = st.columns(2)

        col1.metric("Selected file", uploaded_file.name)
        col2.metric("File size", f"{file_size_mb:.2f} MB")

        if uploaded_file.size > 100 * 1024 * 1024:

            st.error("The maximum supported file size is 100 MB.")

        else:

            include_investigation = st.checkbox(
                "Include controlled maintenance investigation",
                value=False,
                help=(
                    "Optionally run the controlled AI investigation "
                    "after the diagnostic and GenAI explanation. "
                    "It provides evidence, uncertainties and proposed "
                    "inspection steps. Human approval remains required."
                ),
            )

            if st.button(
                "Run bearing diagnosis",
                type="primary",
                use_container_width=True,
            ):

                spinner_message = (
                    "Running preprocessing, four ML models, "
                    "validation, GenAI explanation and controlled "
                    "maintenance investigation. This may take longer..."
                    if include_investigation
                    else
                    "Running preprocessing, four ML models, "
                    "validation and GenAI explanation. "
                    "This may take several minutes..."
                )

                with st.spinner(spinner_message):

                    result, error = submit_diagnostic(
                        uploaded_file,
                        include_investigation=include_investigation,
                    )

                if error:

                    st.error(error)

                    st.session_state.diagnostic_history.append({
                        "recording": uploaded_file.name,
                        "time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "status": "Failed",
                    })

                elif result:

                    st.session_state.latest_diagnostic = result

                    st.session_state.diagnostic_history.append({
                        "recording": result.get(
                            "recording",
                            uploaded_file.name,
                        ),
                        "time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "status": "Completed",
                    })

                    st.success("Diagnostic completed successfully.")

    if "latest_diagnostic" in st.session_state:

        st.divider()

        render_diagnostic(
            st.session_state.latest_diagnostic
        )


# =========================================================
# HISTORY
# =========================================================

elif page == "Diagnostic history":

    st.markdown("## Diagnostic history")

    history = st.session_state.diagnostic_history

    if not history:

        st.info(
            "No diagnostic history is available. "
            "Run a diagnosis to populate this page."
        )

    else:

        history_frame = pd.DataFrame([
            {
                "Recording": item["recording"],
                "Date and time": item["time"],
                "Status": item["status"],
            }
            for item in reversed(history)
        ])

        st.dataframe(
            history_frame,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "History is stored in the current Streamlit session only. "
            "It is not persistent database storage."
        )

        if st.button("Clear session history"):

            st.session_state.diagnostic_history = []
            st.rerun()

        if "latest_diagnostic" in st.session_state:

            st.divider()

            st.markdown("### Latest diagnostic report")

            render_diagnostic(
                st.session_state.latest_diagnostic
            )


# =========================================================
# SYSTEM INFORMATION
# =========================================================

elif page == "System information":

    st.markdown("## System information")

    api_info, error = get_api_info()

    if error:

        st.error(
            f"Could not retrieve backend information: {error}"
        )

    else:

        st.success("Backend information retrieved.")

        st.markdown("### Backend configuration")

        st.json(api_info)

    st.markdown("### Engineering boundaries")

    st.warning(
        """
        This is an experimental predictive-maintenance prototype.

        - Model agreement is not a failure probability.
        - Classification scores are not calibrated probabilities.
        - A Normal classification does not prove equipment is fault-free.
        - An Outer-race fault classification is not physical confirmation.
        - Independent evaluation is required before operational use.
        """
    )

    st.markdown("### Technology stack")

    st.write(
        "- Python and scikit-learn for machine learning\n"
        "- FastAPI for the diagnostic API\n"
        "- Streamlit for the dashboard\n"
        "- Ollama and Qwen for local GenAI explanations\n"
        "- Docker and GitHub Actions for containerization and CI/CD"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Industrial Intelligence | Experimental research prototype | "
    "Machine-learning classifications are not confirmed equipment diagnoses."
)
