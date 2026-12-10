# Industrial Intelligence

### AI-Powered Predictive Maintenance for Industrial Bearings

Industrial Intelligence is an experimental machine-learning and Generative AI project that investigates vibration-based bearing fault classification.

The project combines vibration signal processing, multiple machine-learning models, prediction-agreement analysis, and a locally running Large Language Model (LLM) to produce an understandable diagnostic explanation.

**Project status:** Experimental research prototype
**Primary dataset for the diagnostic application:** Paderborn Bearing Dataset
**Application classification scope:** Normal and Outer-race fault
**LLM provider:** Local Ollama

---

## 1. Project Overview

Industrial machinery depends on rotating components such as bearings. Bearing damage can affect equipment reliability and maintenance requirements.

This project explores how vibration signals can be processed into numerical features and used by machine-learning models to identify patterns associated with bearing conditions.

The diagnostic pipeline:

1. Loads a Paderborn MATLAB vibration recording.
2. Checks recording data and timestamp quality.
3. Divides the vibration signal into overlapping windows.
4. Extracts 11 time-domain and frequency-domain features.
5. Applies recording-level RMS normalization.
6. Evaluates the recording using four trained machine-learning models.
7. Compares the individual model predictions.
8. Uses a local Ollama model to generate a plain-language explanation.
9. Validates that the LLM has not changed the machine-learning predictions.
10. Produces a structured diagnostic report.

The system is intended for research and experimentation. It is not a certified industrial fault-detection or safety system.

## 2. System Architecture

The following additional diagrams document the complete application and infrastructure architecture:

- [Architecture and UML Diagram Index](docs/diagrams/README.md)
- [DevOps and CI/CD Architecture](docs/diagrams/devops-cicd.mmd)
- [Kubernetes Architecture](docs/diagrams/kubernetes-architecture.mmd)
- [Monitoring and Centralized Logging](docs/diagrams/monitoring-logging.mmd)


```mermaid
flowchart TD
    A["Paderborn MATLAB Recording"] --> B["Recording Validation"]
    B --> C["Windowing and Signal Processing"]
    C --> D["11 Vibration Features"]
    D --> E["Recording-Level RMS Normalization"]

    E --> F["Random Forest"]
    E --> G["Extra Trees"]
    E --> H["Logistic Regression"]
    E --> I["HistGradientBoosting"]

    F --> J["Python Prediction Validation"]
    G --> J
    H --> J
    I --> J

    J --> K["Model Agreement Analysis"]
    K --> L["Local Ollama LLM"]
    L --> M["Validated Diagnostic Explanation"]

    J --> N["Final Diagnostic Report"]
    M --> N
```

### Prediction authority

Machine-learning predictions are authoritative within this prototype.

Python validates the individual predictions and agreement information before producing the final report.

The LLM is used only to explain the results in accessible language. It cannot:

- Change individual model predictions.
- Select a winning machine-learning model.
- Override model-agreement information.
- Establish a physically confirmed bearing defect.
- Calculate remaining useful life or failure probability.

## 3. Machine-Learning Models

The application contains four trained Paderborn model artifacts.

| Model | Implementation |
|---|---|
| Random Forest | `RandomForestClassifier` |
| Extra Trees | `ExtraTreesClassifier` |
| Logistic Regression | `LogisticRegression` with `StandardScaler` |
| HistGradientBoosting | `HistGradientBoostingClassifier` |

All four application models were trained using four Paderborn specimens:

| Specimen | Application training condition |
|---|---|
| K001 | Normal |
| K002 | Normal |
| KA04 | Outer-race fault |
| KA15 | Outer-race fault |

The application currently supports two output classes:

- Normal
- Outer-race fault

The expanded research dataset contains additional conditions, including inner-race fault and mixed damage. These are not currently supported by the four-model application.

## 4. Feature Engineering

The preprocessing pipeline extracts 11 numerical features from each vibration window.

### Time-domain features

1. Mean
2. Standard deviation
3. RMS
4. Peak-to-peak amplitude
5. Absolute peak
6. Skewness
7. Kurtosis
8. Crest factor

### Frequency-domain features

9. Dominant frequency
10. Spectral centroid
11. Spectral entropy

### Signal processing configuration

| Parameter | Configuration |
|---|---:|
| Nominal sampling rate | 64,000 Hz |
| Window size | 10,923 samples |
| Window overlap | Approximately 50% |
| Feature count | 11 |
| Spectral estimation | Welch method |

### Recording-level normalization

Five amplitude-related features are normalized using the median RMS of the complete recording:

- Mean
- Standard deviation
- RMS
- Peak-to-peak amplitude
- Absolute peak

The remaining six features are unchanged.

**Important:** This normalization uses information from the complete recording. The current implementation is therefore an offline recording-analysis approach, not a validated real-time streaming implementation.

## 5. Generative AI Integration

The project uses Ollama to run a language model locally.

Default configuration:

| Setting | Value |
|---|---|
| Provider | Ollama |
| Default model | `qwen2.5:1.5b` |
| Default endpoint | `http://localhost:11434` |
| API interface | Ollama chat API |
| Response format | JSON |

The LLM receives validated classification information and generates:

- Plain-language explanation
- Observations
- Recommended inspection
- Limitations

Python determines the inspection recommendation and replaces the corresponding LLM-generated field. This prevents the LLM from controlling that recommendation.

The generated explanation is not verified engineering evidence.

## 6. Evaluation and Research Results

The project includes experiments using:

- Case Western Reserve University (CWRU) bearing data.
- Paderborn University bearing data.
- Within-dataset evaluation.
- Load-independent evaluation.
- Cross-dataset evaluation.
- Specimen-holdout evaluation.
- Feature ablation.
- Model-family comparison.
- Recording-grouped cross-validation.

### Four-class recording-grouped cross-validation

The expanded Paderborn dataset contains 120 recordings from six physical specimens.

A four-fold StratifiedGroupKFold experiment grouped windows by recording, preventing windows from the same recording from appearing in both training and testing partitions.

Reported recording-level results:

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Macro F1 | 100% |
| Balanced accuracy | 100% |

These results must be interpreted carefully: all six physical specimens occur in both training and testing across the folds. This evaluates recordings from represented specimens, not previously unseen physical specimens.

### Two-class specimen-holdout model comparison

A separate experiment trained fresh models in two specimen-holdout directions.

| Model | Mean recording accuracy |
|---|---:|
| Random Forest | 100% |
| Extra Trees | 100% |
| Logistic Regression | 100% |
| HistGradientBoosting | 50% |

The HistGradientBoosting model performed inconsistently across the two directions.

These experimental results are separate from the four application model artifacts, which were subsequently trained using all four selected specimens.

### Evaluation limitations

The results do not establish generalization to arbitrary industrial motors or previously unseen bearing specimens.

Other important limitations include:

- Limited physical specimen diversity.
- Dataset and sensor distribution differences.
- Offline recording-level normalization.
- Uncalibrated model scores.
- Limited evidence for real-world deployment.
- No independent test set for the final application artifacts.

For the complete experimental methodology, metrics, confusion matrices, and interpretation, see:

**[Model Evaluation Report](docs/MODEL_EVALUATION_REPORT.md)**

## 7. Project Structure

```text
industrial-intelligence/
│
├── artifacts/
│   └── models/
│       ├── paderborn_rf.joblib
│       ├── paderborn_extra_trees.joblib
│       ├── paderborn_logistic_regression.joblib
│       ├── paderborn_hist_gradient_boosting.joblib
│       └── model metadata files
│
├── data/
│   ├── raw/
│   │   └── paderborn/
│   │       └── extracted/
│   ├── processed/
│   └── metadata/
│       ├── cwru/
│       ├── paderborn/
│       └── model_evaluation/
│
├── docs/
│   └── MODEL_EVALUATION_REPORT.md
│
├── src/
│   ├── llm/
│   │   ├── maintenance_explainer.py
│   │   └── ollama_client.py
│   │
│   └── ml/
│       ├── paderborn_preprocessing.py
│       ├── paderborn_inference.py
│       ├── train_paderborn_model.py
│       ├── train_paderborn_model_families.py
│       └── run_paderborn_diagnostic.py
│
├── tests/
│   ├── test_maintenance_explainer.py
│   └── test_diagnostic_runner.py
│
└── README.md
```

Raw MATLAB recordings are excluded from Git because of their size. The `data/raw/` directory must be populated separately when running inference.

## 8. Installation and Setup

### Prerequisites

- Linux, macOS, or another compatible Python environment.
- Python 3.14 (the current development environment uses Python 3.14.4).
- pip.
- Ollama.
- The Paderborn MATLAB recording files.
- Git.

### Step 1: Clone the repository

```bash
git clone https://github.com/HaroonIMS/industrial-intelligence.git

cd industrial-intelligence
```

### Step 2: Create a virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Step 3: Install Python dependencies

```bash
python -m pip install --upgrade pip

python -m pip install \
    numpy \
    scipy \
    pandas \
    scikit-learn \
    joblib
```

The trained model artifacts were created using scikit-learn. Using compatible dependency versions is important when loading serialized model files.

### Step 4: Install and configure Ollama

Install Ollama using the official instructions:

https://ollama.com/download

Download the configured model:

```bash
ollama pull qwen2.5:1.5b
```

Make sure the Ollama service is running.

Check the service:

```bash
curl http://localhost:11434/api/tags
```

The application defaults to this endpoint and model:

```text
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b
```

You can override these settings using environment variables.

## 9. Dataset Setup

The diagnostic application requires Paderborn MATLAB recordings.

Place the extracted recordings in the following structure:

```text
data/
└── raw/
    └── paderborn/
        └── extracted/
            ├── K001/
            ├── K002/
            ├── KA04/
            └── KA15/
```

For example:

```text
data/raw/paderborn/extracted/KA04/N15_M07_F10_KA04_1.mat
```

The four model artifacts expect the feature definitions and preprocessing configuration used during training.

The raw dataset is not included in this Git repository. Obtain it from the appropriate Paderborn research dataset source and respect its usage conditions.

## 10. Running the Diagnostic

Activate the virtual environment:

```bash
cd ~/industrial-intelligence

source .venv/bin/activate
```

Ensure Ollama is running and the required model is available.

Run the diagnostic against a MATLAB recording:

```bash
python -m src.ml.run_paderborn_diagnostic \
    data/raw/paderborn/extracted/KA04/N15_M07_F10_KA04_1.mat
```

The application will:

1. Load and process the recording.
2. Run all four machine-learning models.
3. Display individual predictions.
4. Calculate model agreement.
5. Request a local Ollama explanation.
6. Validate prediction integrity.
7. Print the final diagnostic report.

Replace the example recording path with the path to another supported Paderborn recording.

## 11. Running Tests

The project uses Python's built-in `unittest` framework.

Run all tests:

```bash
python -m unittest discover \
    -s tests \
    -p 'test_*.py' \
    -v
```

The tests cover:

- Normal unanimous predictions.
- Outer-race fault unanimous predictions.
- Disagreement between models.
- LLM recommendation validation.
- Invalid prediction rejection.
- Inconsistent model-agreement rejection.
- Invalid classification-score rejection.
- Malformed explanation rejection.
- Diagnostic report generation.
- Prediction-integrity verification.

The tests mock the LLM response where appropriate, so the unit test suite does not require a running Ollama service.

## 12. Important Limitations

This project is an experimental research prototype.

It should not be used as the sole basis for industrial maintenance or safety decisions.

In particular:

- Classification is limited to the two classes supported by the current application.
- The four application models were trained on four selected physical specimens.
- Application smoke tests are not independent validation.
- Research cross-validation results do not prove unseen-specimen generalization.
- Model scores are not calibrated probabilities or failure likelihoods.
- Model agreement does not establish physical correctness.
- An LLM-generated explanation is not a confirmed engineering diagnosis.
- Physical inspection and additional measurements are required to investigate suspected faults.

## 13. Future Research Directions

Potential future development includes:

- Evaluation on additional physical bearing specimens.
- More robust specimen-independent validation.
- Further investigation of cross-dataset distribution shift.
- Improved feature representations.
- Additional bearing fault classes in the application.
- Streaming vibration analysis.
- Real-time inference evaluation.
- More extensive validation of the maintenance explanation system.


## 14. DevOps, Deployment and Observability

The project includes containerization, automated build and test workflows,
container image publishing, Kubernetes deployment manifests, infrastructure
monitoring, and centralized log collection.

### 14.1 Docker Containerization

Docker multi-stage builds are used to create the application image.
The same application image supports separate API and Streamlit containers.

### 14.2 GitHub Actions CI/CD

The GitHub Actions workflow is defined in
`.github/workflows/ci.yml`.

The workflow includes:

1. Source checkout and Docker Buildx setup.
2. Building the Docker test target.
3. Running automated tests.
4. Building the application image.
5. Publishing the application image to GitHub Container Registry (GHCR)
   on eligible pushes to the `main` branch.

Published images use the repository's Git commit SHA as a tag, along with
the `latest` tag.

**Deployment distinction:** The GitHub Actions workflow builds, tests, and
publishes images. It does not automatically deploy the Kubernetes manifests.
Kubernetes deployment is managed separately.

### 14.3 Kubernetes Orchestration

The Kubernetes configuration is maintained in `k8s/`.

It includes:

- A dedicated `industrial-intelligence` namespace.
- ConfigMap-based application configuration.
- An API Deployment with a ClusterIP Service on port `8000`.
- A Streamlit dashboard Deployment with a NodePort Service on port `30080`.
- Resource requests and limits.
- Startup, readiness, and liveness probes.
- Container security settings, including non-root execution and
  dropped Linux capabilities.

The API and dashboard communicate through the Kubernetes Service.

### 14.4 EC2 Deployment Configuration

A separate Docker Compose deployment configuration is maintained in
`deploy/ec2/compose.yaml`.

This deployment uses the application image published to GHCR and includes:

- FastAPI service on host port `8001`.
- Streamlit dashboard on host port `8502`.
- Nginx reverse proxy.
- Configuration for the local Ollama model service.

This EC2 Docker Compose configuration is separate from the Kubernetes
manifests. They represent different deployment configurations.

### 14.5 Infrastructure Monitoring

The monitoring stack includes:

- **Prometheus:** Metrics collection and alert-rule evaluation.
- **Grafana:** Metrics visualization and dashboards.
- **Alertmanager:** Alert handling.
- **Node Exporter:** Host-level metrics.
- **kube-state-metrics:** Kubernetes object and state metrics.
- **cAdvisor:** Container resource metrics.

Prometheus collects metrics from the API and infrastructure monitoring
components. Grafana presents the collected metrics, while Alertmanager
handles alerts generated by Prometheus.

### 14.6 Centralized Logging

The centralized logging pipeline uses:

- **Fluent Bit:** Collects container logs from Kubernetes nodes.
- **Elasticsearch:** Stores and indexes collected logs.
- **Kibana:** Provides an interface for searching and exploring logs.

The pipeline is:

`Kubernetes container logs → Fluent Bit → Elasticsearch → Kibana`

---

## 15. Project Evidence and Screenshots

The following screenshots document the application's functionality,
AI/ML and GenAI components, CI/CD workflow, monitoring, logging, and tests.

All evidence images are stored in [`docs/evidence/`](docs/evidence/).

### 15.1 Application and Machine-Learning Evidence

**Streamlit dashboard and recording upload**

<p align="center">
  <img src="docs/evidence/dashboard-and-upload.png" alt="Industrial Intelligence Streamlit dashboard and recording upload" width="900">
</p>

**Machine-learning model predictions**

<p align="center">
  <img src="docs/evidence/models-prediction.png" alt="Bearing diagnostic model predictions" width="900">
</p>

### 15.2 Generative AI, RAG and Prediction Integrity

**Generative AI explanation**

<p align="center">
  <img src="docs/evidence/generative-ai.png" alt="Local Generative AI diagnostic explanation" width="900">
</p>

**Maintenance investigation**

<p align="center">
  <img src="docs/evidence/maintenance-investigation.png" alt="Maintenance investigation results" width="900">
</p>

**Prediction integrity checks**

<p align="center">
  <img src="docs/evidence/prediction-integrity-checks.png" alt="Validation of machine-learning prediction integrity" width="900">
</p>

### 15.3 DevOps and CI/CD Evidence

**GitHub Actions CI/CD pipeline**

<p align="center">
  <img src="docs/evidence/github-actions-cicd-pipeline.png" alt="GitHub Actions continuous integration and image publishing pipeline" width="900">
</p>

### 15.4 Monitoring and Observability Evidence

**Grafana infrastructure dashboard**

<p align="center">
  <img src="docs/evidence/grafana-dashboard-1.png" alt="Grafana infrastructure monitoring dashboard" width="900">
</p>

**Additional Grafana monitoring view**

<p align="center">
  <img src="docs/evidence/grafana-dashboard-2.png" alt="Additional Grafana monitoring panels" width="900">
</p>

**Alertmanager**

<p align="center">
  <img src="docs/evidence/alertmanager-dashboard.png" alt="Alertmanager interface" width="900">
</p>

### 15.5 Centralized Logging Evidence

**Kibana centralized logs**

<p align="center">
  <img src="docs/evidence/kibana-centralized-logs.png" alt="Kibana centralized container logs" width="900">
</p>

### 15.6 Automated Testing Evidence

The following screenshots provide supporting evidence for the automated
test coverage.

<details>
<summary>View API, RAG, retrieval and LLM client test evidence</summary>

**API HTTP contract tests**

<img src="docs/evidence/api-http-contract-tests.png" alt="API HTTP contract tests" width="900">

**API metrics tests**

<img src="docs/evidence/api-metrics-tests.png" alt="API metrics tests" width="900">

**Streamlit API client tests**

<img src="docs/evidence/streamlit-api-client-tests.png" alt="Streamlit API client tests" width="900">

**Knowledge retrieval tests**

<img src="docs/evidence/knowledge-retrieval-tests.png" alt="Knowledge retrieval tests" width="900">

**RAG integration tests**

<img src="docs/evidence/rag-integration-tests.png" alt="RAG integration tests" width="900">

**LangChain and Ollama client tests**

<img src="docs/evidence/langchain-ollama-client-tests.png" alt="LangChain and Ollama client tests" width="900">

</details>

---

## 16. Detailed Documentation

- [Architecture and UML Diagrams](docs/diagrams/README.md)
- [Complete LaTeX Project Report (PDF)](docs/latex-report/main.pdf)
- [LaTeX Report Source (main.tex)](docs/latex-report/main.tex)
- [LaTeX Chapters and Appendices](docs/latex-report/chapters/)


For the full research methodology and experimental evidence:

- [Model Evaluation Report](docs/MODEL_EVALUATION_REPORT.md)

## 17. Repository

GitHub:

https://github.com/HaroonIMS/industrial-intelligence

---

**Industrial Intelligence — An experimental ML + local GenAI approach to vibration-based bearing condition classification.**
