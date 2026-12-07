# TurboGuard: Predictive Maintenance MLOps on Kubernetes

[![ci](https://github.com/Bidarva/turboguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Bidarva/turboguard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Kubernetes](https://img.shields.io/badge/kubernetes-ready-326ce5)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

TurboGuard predicts how many more flight cycles a jet engine can run before it fails, with a
**90% range**, and tells maintenance teams which engines to service first. It is built as a
complete MLOps system, not a notebook:

**train and compare models (PyTorch, scikit-learn) → track and register them (MLflow) → export to
ONNX → serve (FastAPI) → deploy (Docker, Kubernetes) → monitor (Prometheus, Grafana, drift alerts)
→ automate (GitHub Actions, Terraform for AWS EKS).**

Every push runs the tests, builds the image, and **deploys the whole stack to a real Kubernetes
cluster in CI**, sends traffic with a simulated sensor fault, and checks that Prometheus sees the
pods and raises the drift signal.

![Predicted vs actual remaining life for the 100 test engines](docs/rul_predictions.png)

## Results

Data: NASA C-MAPSS FD001 turbofan engines. Engines are split by engine, never by row: 70 for
training, 15 for choosing the model, 15 for calibrating the range. The 100 official test engines
are only used for the final numbers below. Remaining life is capped at 125 cycles, the standard
setting for this dataset.

| Model | Validation RMSE (chooses the model) | Test RMSE | Test MAE | NASA score ↓ |
|---|---|---|---|---|
| Ridge regression (trend features) | 17.04 | 15.42 | 12.51 | 435 |
| Gradient boosting (trend features) | 13.39 | **12.80** | **9.62** | **241** |
| **Hybrid 1D-CNN, PyTorch (champion)** | **12.76** | 13.57 | 10.13 | 308 |

- The CNN was best on validation, so the pipeline promoted it to `champion` in the MLflow
  registry. On the test engines gradient boosting was slightly better. I report this as it is: with
  only 100 engines per split, the two models are close, and the model choice must not peek at the
  test set.
- **90% range:** ±23.5 cycles (split conformal prediction on the calibration engines). It
  contained the true value for **92%** of the test engines.
- **Maintenance decision:** an engine is "urgent" when the *lower* end of its range is under 20
  cycles. All **13 of 13** test engines that were truly within 20 cycles of failure were flagged,
  **0 missed**; only 1 flagged engine had more than 50 cycles left.

![MLflow: the three candidate runs and the CNN's learning curves](docs/mlflow_runs.png)

## Architecture

```mermaid
flowchart LR
    D[NASA C-MAPSS<br/>sensor data] --> T[src/train.py<br/>Ridge · Gradient boosting · PyTorch CNN]
    T --> M[(MLflow<br/>runs + model registry)]
    M -- champion --> O[ONNX model]
    O --> A[FastAPI on ONNX Runtime<br/>/predict · /drift · /metrics]
    A --> K[Kubernetes<br/>Deployment · HPA · PDB]
    K --> P[Prometheus<br/>ServiceMonitor + alert rules]
    P --> G[Grafana dashboard]
    A --> S[Streamlit fleet view]
    CI[GitHub Actions] -- test · build · kind e2e --> K
    TF[Terraform] -- EKS · VPC · ECR --> K
```

## What makes it production-style

| Concern | How it is handled |
|---|---|
| Experiment tracking | Every model is an MLflow run with parameters, learning curves and metrics |
| Model selection | Best validation score becomes version N with alias `champion` in the registry |
| Small, fast serving | The PyTorch model is exported to ONNX; the image has no PyTorch (96 KB model) |
| Correctness | A test checks that the ONNX model gives the same answers as the registered PyTorch model |
| Uncertainty | Conformal 90% range; maintenance advice uses its lower end, so it errs on the safe side |
| Monitoring | Prometheus metrics: predictions by status, latency, predicted life, drift per sensor |
| Data drift | Population Stability Index of recent sensor data vs training data; alert above 0.25 |
| Kubernetes | 2 replicas, rolling updates with no downtime, autoscaling 2–6 pods, readiness/liveness probes, non-root, read-only filesystem |
| Infrastructure as code | Terraform for a VPC, an EKS cluster with Spot nodes, and an ECR registry |
| CI/CD | Lint, 16 tests, Terraform validate, image to GHCR, full deploy test on a kind cluster |

### Drift detection in action

`scripts/simulate_traffic.py` sends the fleet's data to the API every round. From round 12 one
sensor (s11) reads slightly too high, like a sensor that lost its calibration. The monitor raises
the alarm within two rounds:

![Drift monitor catching a miscalibrated sensor](docs/drift_demo.png)

During normal traffic the PSI stays between 0.16 and 0.23, because test engines are mid-life while
the training data covers whole lives. That is why the alarm is set at 0.25, the usual "significant
shift" level, rather than 0.1.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/predict` | One engine's recent cycles → `rul_cycles`, `lower`, `upper`, `status` |
| POST | `/predict/fleet` | Up to 500 engines, most urgent first, with a summary |
| GET | `/drift` | Drift status and PSI per sensor |
| GET | `/model` | Serving model, version and MLflow run id |
| GET | `/metrics` | Prometheus metrics |
| GET | `/health`, `/ready` | Kubernetes probes |

Each reading is one cycle with the 14 sensors used by the model (`s2, s3, s4, s7, s8, s9, s11, s12,
s13, s14, s15, s17, s20, s21`). Up to the last 30 cycles are used; shorter histories are padded.

## Run it

**1. Locally**

```bash
git clone https://github.com/Bidarva/turboguard.git && cd turboguard
pip install -r api/requirements.txt -r requirements-train.txt -r dashboard/requirements.txt

python -m pytest                                   # 16 tests
uvicorn api.main:app --port 8000                   # API: http://localhost:8000/docs
streamlit run dashboard/app.py                     # fleet view (second terminal)
python scripts/simulate_traffic.py                 # traffic with a sensor fault
```

Retrain and look at the runs:

```bash
python src/train.py                                # trains 3 models, registers the champion, exports ONNX
mlflow ui --backend-store-uri sqlite:///mlflow.db  # http://localhost:5000
```

**2. On Kubernetes on your laptop (free)** with [kind](https://kind.sigs.k8s.io) or k3d:

```bash
kind create cluster --name turboguard
docker build -t turboguard-api:local . && kind load docker-image turboguard-api:local --name turboguard

helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace \
  -f k8s/monitoring/kube-prometheus-stack-values.yaml

kubectl apply -k k8s/overlays/kind      # API: Deployment, Service, HPA, PodDisruptionBudget
kubectl apply -k k8s/monitoring         # ServiceMonitor, alert rules, Grafana dashboard
kubectl -n turboguard port-forward svc/turboguard-api 8000:80
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80   # dashboard "TurboGuard"
```

**3. On AWS EKS** (costs money while it runs; destroy it after a demo):

```bash
cd terraform && terraform init && terraform apply
$(terraform output -raw configure_kubectl)
# push the image to the ECR URL from `terraform output`, set it in k8s/base/kustomization.yaml,
# then kubectl apply -k k8s/base and the monitoring steps above
terraform destroy
```

## Project layout

```
turboguard/          data prep, model, drift monitor, serving
src/train.py         training, comparison, MLflow tracking and registry, ONNX export
api/                 FastAPI service with Prometheus metrics
dashboard/           Streamlit fleet view
k8s/base             Deployment, Service, HPA, PDB (kustomize)
k8s/overlays/kind    local cluster settings
k8s/monitoring       ServiceMonitor, PrometheusRule, Grafana dashboard, Helm values
terraform/           VPC + EKS + ECR
scripts/             traffic simulator and figures
tests/               unit, API and ONNX-vs-PyTorch tests
```

## What I learned

- The deep model did not win everywhere. Choosing it on validation and reporting the test result
  honestly is more useful than tuning until the table looks good.
- A drift threshold needs to be set from normal traffic. With the textbook 0.1, normal mid-life
  engines would raise false alarms all day.
- Exporting to ONNX cut the serving image down a lot and removed PyTorch from production, and a
  single test guarantees the exported model still matches the registered one.
- Testing the Kubernetes deployment in CI catches mistakes, such as a wrong probe path or a missing
  writable `/tmp` on a read-only filesystem, before they reach a real cluster.

## Data and credits

NASA C-MAPSS turbofan engine degradation simulation data (FD001), from the NASA Prognostics Center
of Excellence data repository. Downloaded at run time; not stored in this repository.

Built by [Bidarva Mondal](https://www.linkedin.com/in/bidarva-mondal/), Master of Computing (by
Research) student at Multimedia University, Malaysia. MIT licensed.
