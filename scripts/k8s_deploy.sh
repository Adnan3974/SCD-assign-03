#!/usr/bin/env bash
set -euo pipefail

eval "$(minikube docker-env)"
docker build -t scd-rag-assistant:2.0.0 .

kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/gate-configmap.yaml
kubectl apply -f k8s/pvc.yaml

if [ -n "${GEMINI_API_KEY:-}" ]; then
  kubectl -n scd-rag create secret generic scd-rag-secret \
    --from-literal=GEMINI_API_KEY="${GEMINI_API_KEY}" \
    --dry-run=client -o yaml | kubectl apply -f -
else
  kubectl apply -f k8s/secret.yaml
fi

kubectl apply -f k8s/chromadb-service.yaml
kubectl apply -f k8s/chromadb-statefulset.yaml
kubectl -n scd-rag rollout status statefulset/chromadb --timeout=180s

kubectl -n scd-rag delete job scd-rag-ingest --ignore-not-found
kubectl apply -f k8s/ingest-job.yaml
kubectl -n scd-rag wait --for=condition=complete job/scd-rag-ingest --timeout=240s

kubectl apply -f k8s/ingest-cronjob.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl -n scd-rag rollout status deployment/scd-rag-api --timeout=180s

minikube service scd-rag-service -n scd-rag --url
