# Phase 7: Local Kubernetes

These manifests run the Compose images in a local Kubernetes cluster. They use
one replica per service, CPU inference, resource requests/limits, probes, a
private backend service, and a 1 GiB PVC for generated result images. The
frontend is reached with `kubectl port-forward`; no pod IP or backend port is
published to the host.

The manifest YAML parses and its one-replica/private-service/local-image
settings have been checked.

## Prerequisites and image check

Use Docker Desktop Kubernetes with the existing Docker Desktop Engine. Build the
images first from the project root:

```powershell
docker compose build
docker image inspect icc-backend:latest icc-frontend:latest
```

The Deployments use `imagePullPolicy: Never`, which keeps Kubernetes on these
local images and avoids pulling from a registry. Docker Desktop's `kind` node
has a separate containerd image store. After each image build, import the two
images into the one-node control plane, then restart the Deployments:

```powershell
cmd.exe /d /s /c "docker save icc-backend:latest icc-frontend:latest | docker exec -i desktop-control-plane ctr --address /run/containerd/containerd.sock -n k8s.io images import -"
kubectl -n xbd-monitoring rollout restart deployment/backend deployment/frontend
```

This imports images locally and does not publish them to a registry.

## Deploy

After the local Kubernetes context is ready:

```powershell
kubectl config current-context
kubectl apply -f kubernetes/namespace.yaml
kubectl apply -f kubernetes/storage/results-pvc.yaml
kubectl apply -f kubernetes/backend/deployment.yaml
kubectl apply -f kubernetes/backend/service.yaml
kubectl apply -f kubernetes/frontend/deployment.yaml
kubectl apply -f kubernetes/frontend/service.yaml
kubectl -n xbd-monitoring get pods,services,pvc
kubectl -n xbd-monitoring rollout status deployment/backend
kubectl -n xbd-monitoring rollout status deployment/frontend
```

In another terminal, forward the dashboard to localhost:

```powershell
kubectl -n xbd-monitoring port-forward service/frontend 8081:8080
```

Open `http://127.0.0.1:8081`. The frontend's Nginx proxy resolves the backend
through the private `backend` ClusterIP Service.

## Verify and troubleshoot

```powershell
kubectl -n xbd-monitoring get pods -o wide
kubectl -n xbd-monitoring logs deployment/backend
kubectl -n xbd-monitoring logs deployment/frontend
kubectl -n xbd-monitoring describe pod -l app=backend
kubectl -n xbd-monitoring rollout restart deployment/backend
kubectl -n xbd-monitoring rollout status deployment/backend
```

Check the backend readiness probe (`/api/status`) before trying inference. If a
pod reports `ImagePullBackOff`, repeat the local image import above. If the PVC
stays Pending, inspect available storage classes with `kubectl get storageclass`.

## Stop and remove

Stop port-forwarding with `Ctrl+C`. Remove the deployment and PVC with:

```powershell
kubectl delete namespace xbd-monitoring
```

Deleting the namespace also deletes the PVC and its generated result images.
Docker images remain available for reuse. Stop Docker Desktop Kubernetes from
Docker Desktop settings when finished if you need to return its memory to the
computer.

## Costs and resource use

This local deployment creates no AWS resources and has no cloud charges. The
backend uses CPU only and requests 250 millicores/512 MiB, with limits of 2 CPU
cores/1.5 GiB. The frontend requests 50 millicores/64 MiB, with limits of 250
millicores/256 MiB. Docker Desktop Kubernetes itself uses additional memory.

## Validation performed

- Docker Desktop Kubernetes `kind`, one node, v1.36.1; node Ready.
- All six manifests passed `kubectl apply --dry-run=client` validation and were
  applied to the `xbd-monitoring` namespace.
- Both Deployments reached 1/1 Ready. The `results-data` PVC bound to a local
  1 GiB volume; frontend and backend Services remained ClusterIP.
- Through localhost port-forward, a held-out crop produced `major-damage` at
  0.8208 confidence. The original, heatmap, and overlay URLs all returned image
  bytes.
- Restarted the backend Deployment. Rollout completed, `/api/status` showed
  the model loaded, and all three result images remained available from the
  PVC after restart.
- The temporary port-forward was stopped after checks. The Deployments remain
  running; use the port-forward command above to access the dashboard.
