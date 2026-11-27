# Kubernetes (Minikube) Deployment Guide — Part F

Every manifest required to bring up the full RAGOps pipeline on a fresh cluster lives under `k8s/`.

## 1. Start Minikube & Build Image

```bash
minikube start --cpus=2 --memory=4096
eval "$(minikube docker-env)"
docker build -t scd-rag-assistant:2.0.0 .
```

## 2. F1 — Deploy Namespace, ConfigMaps, Secret, PVC, ChromaDB StatefulSet & API

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/gate-configmap.yaml
kubectl apply -f k8s/pvc.yaml

# Create Secret with your Gemini API key (or apply k8s/secret.yaml for mock mode)
kubectl -n scd-rag create secret generic scd-rag-secret \
  --from-literal=GEMINI_API_KEY="${GEMINI_API_KEY:-REPLACE_WITH_YOUR_GEMINI_API_KEY}" \
  --dry-run=client -o yaml | kubectl apply -f -

# Deploy StatefulSet vector store first and wait until ready
kubectl apply -f k8s/chromadb-service.yaml
kubectl apply -f k8s/chromadb-statefulset.yaml
kubectl -n scd-rag rollout status statefulset/chromadb --timeout=180s
```

## 3. F2 — Run Ingestion Job, CronJob & Evaluation Gate Job

The Ingestion Job is the **sole writer** to ChromaDB (`ALLOW_API_INGEST=false` on the API Deployment).

```bash
# Run Batch A ingestion Job
kubectl apply -f k8s/ingest-job.yaml
kubectl -n scd-rag wait --for=condition=complete job/scd-rag-ingest --timeout=240s
kubectl -n scd-rag logs job/scd-rag-ingest

# Schedule recurring ingestion CronJob
kubectl apply -f k8s/ingest-cronjob.yaml

# Deploy API Deployment & Service after index is populated
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl -n scd-rag rollout status deployment/scd-rag-api --timeout=180s

# Run Part B + Part C Release Gate as a Kubernetes Job
kubectl apply -f k8s/eval-job.yaml
kubectl -n scd-rag wait --for=condition=complete job/scd-rag-eval --timeout=240s
kubectl -n scd-rag logs job/scd-rag-eval
```

### Demonstrate ConfigMap Threshold Control (without rebuilding the image)

```bash
# Tighten GATE_MIN_FAITHFULNESS above 1.0 to force a gate failure:
kubectl -n scd-rag patch configmap scd-rag-gate-config --type merge -p '{"data":{"GATE_MIN_FAITHFULNESS":"0.99"}}'
kubectl delete job scd-rag-eval -n scd-rag
kubectl apply -f k8s/eval-job.yaml
kubectl -n scd-rag logs -f job/scd-rag-eval   # Exits non-zero (Failed)

# Restore threshold:
kubectl apply -f k8s/gate-configmap.yaml
```

## 4. F3 — Controlled Release & Rollback

```bash
# 1. Ingest into candidate collection & deploy candidate Deployment + Service
kubectl apply -f k8s/ingest-candidate-job.yaml
kubectl -n scd-rag wait --for=condition=complete job/scd-rag-ingest-candidate --timeout=240s
kubectl apply -f k8s/candidate-deployment.yaml
kubectl apply -f k8s/candidate-service.yaml

# 2. Gate candidate via Kubernetes Job
kubectl apply -f k8s/eval-candidate-job.yaml
kubectl -n scd-rag wait --for=condition=complete job/scd-rag-eval-candidate --timeout=240s
kubectl -n scd-rag logs job/scd-rag-eval-candidate

# 3. Promote candidate to live Deployment via RollingUpdate (maxUnavailable: 0)
kubectl -n scd-rag set env deployment/scd-rag-api COLLECTION_VERSION=2.0.0 EMBEDDING_VERSION=1.1.0 TOP_K=6 PROMPT_TEMPLATE_VERSION=v2
kubectl -n scd-rag rollout status deployment/scd-rag-api --timeout=180s

# 4. Rollback a bad release and inspect trace showing restored collection & embedding version
kubectl -n scd-rag rollout undo deployment/scd-rag-api
kubectl -n scd-rag rollout status deployment/scd-rag-api --timeout=180s
```

## 5. F4 — Observability & Demo Verification Commands

```bash
# Inspect all resources in namespace
kubectl get all,pvc,configmap,cronjob,job -n scd-rag

# Stream structured JSON trace logs from API pod
kubectl -n scd-rag logs deployment/scd-rag-api --tail=50

# Reach /metrics and /ask via port-forward
kubectl -n scd-rag port-forward svc/scd-rag-service 8000:80
# Then in another terminal:
curl http://localhost:8000/metrics
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question":"What are the three layers in the SCD Assistant architecture?"}'

# Ingest Batch B (unseen batch) on the cluster
kubectl -n scd-rag delete job scd-rag-ingest-batch-b --ignore-not-found
kubectl -n scd-rag create job scd-rag-ingest-batch-b --from=job/scd-rag-ingest --dry-run=client -o yaml | \
  sed 's|/app/data/batch_a|/app/data/batch_b|g; s|batch_a|batch_b|g' | kubectl apply -f -
kubectl -n scd-rag logs -f job/scd-rag-ingest-batch-b
```
