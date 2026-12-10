# Industrial Intelligence — Architecture and UML Diagrams

This directory contains editable source files for the project's architecture
and UML diagrams.

## Architecture diagrams

| File | Description |
|---|---|
| `system-architecture.mmd` | Application, machine learning, RAG, GenAI and diagnostic flow |
| `devops-cicd.mmd` | Docker, GitHub Actions, GHCR, EC2 Compose and separate Kubernetes deployment |
| `kubernetes-architecture.mmd` | Kubernetes namespace, workloads, services, configuration and image |
| `monitoring-logging.mmd` | Prometheus, Grafana, Alertmanager, Fluent Bit, Elasticsearch and Kibana |

## UML diagrams

| File | Description |
|---|---|
| `use-case.puml` | Actors and platform use cases |
| `component.puml` | Software components and their relationships |
| `diagnostic-sequence.puml` | Sequence of a diagnostic request, including optional investigation |
| `deployment.puml` | CI image publishing, EC2 Compose, Kubernetes, monitoring and logging environments |

## Deployment distinction

The GitHub Actions workflow builds and tests Docker images and publishes
the application image to GHCR on eligible pushes to `main`.

The EC2 Docker Compose configuration consumes the GHCR image through a
separate deployment operation.

The Kubernetes manifests represent a separate deployment configuration and
currently reference a locally available application image. GitHub Actions
does not automatically deploy those manifests.
