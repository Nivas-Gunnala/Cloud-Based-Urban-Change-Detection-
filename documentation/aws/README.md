# AWS foundation and deployment plan

## Current state

The project runs locally in Docker Desktop Kubernetes and in AWS on one
`t3.medium` EC2 instance using Docker containers (no EKS). AWS CLI v2.42.1 is
configured with a temporary Learner Lab profile defaulting to US East
(N. Virginia). The AWS foundation stack is deployed and both images are in
private ECR. The EC2 host is `i-0caf405589e8652b8`, currently reachable at
`http://98.92.231.83`. No EKS cluster, NAT gateway, or load balancer has been
created. No dataset was uploaded; model weights are included in the backend
image. The backend instance role successfully wrote and read a temporary S3
object, which was then deleted.

## Proposed EKS architecture

```mermaid
flowchart LR
  User --> DNS[Optional Route 53]
  DNS --> ALB[Application Load Balancer]
  ALB --> Frontend[Frontend service in EKS]
  Frontend --> API[Private backend service in EKS]
  API --> Model[CPU inference and Grad-CAM]
  API --> S3[Private S3 bucket for generated result artifacts]
  ECR[Amazon ECR] --> EKS[EKS worker nodes]
  EKS --> CW[CloudWatch logs and metrics]
  IAM[IAM role for service account or Pod Identity] --> API
```

The first cloud deployment should use the existing two-container design, one
replica per service, CPU inference, private backend service, and S3 for durable
analysis results. Images would be stored in ECR. The public ALB would
route only to the frontend; Nginx would proxy API requests to the private backend
service. Do not put a database in the initial design: current application state
does not require RDS. Route 53, WAF, and a custom domain are optional. HTTPS can
use an ACM certificate if a domain is available.

## Current EC2 demo

The current low-cost AWS deployment runs the same frontend and backend images
on one `t3.medium` host. The security group exposes only HTTP port 80; SSH is
closed, and administration uses Systems Manager. Nginx serves the frontend and
proxies API calls to the private backend container. The backend uses the
instance role for ECR pulls and S3 result storage. The EKS design above remains
an optional future architecture.

Open the demo at [http://98.92.231.83](http://98.92.231.83). This prototype
uses plain HTTP and has no login, so use demo images only and avoid confidential
uploads. A domain and HTTPS termination are needed before public production use.

## Kubernetes compatibility review

- Namespace, Deployments, ClusterIP Services, health probes, resource requests,
  and limits are suitable starting points for EKS.
- The local manifests currently use `imagePullPolicy: Never` and locally named
  images. EKS nodes cannot use Docker Desktop's image store. ECR images are now
  available at the repository URIs below; before EKS, update the manifests to
  use those URIs and `IfNotPresent` or `Always`, and configure ECR pull access
  through the node role.
- The current 1 GiB claim uses local-cluster storage behavior. The backend now
  optionally mirrors generated output images to S3 when `S3_BUCKET_NAME` is set;
  result URLs fall back to S3 after pod replacement. EKS can use an `emptyDir`
  for the short-lived local copy and S3 for persistence, avoiding an EBS CSI/PVC
  dependency. Raw paired scene uploads are not stored by this adapter.
- Configure a workload IAM role with access restricted to the application's
  bucket and required object prefixes. Never put AWS access keys in a pod.
- Configure S3 block-public-access, encryption, lifecycle/retention rules, and
  CORS only if browser access directly to S3 is deliberately selected. The
  default should be backend-mediated access or short-lived presigned URLs.
- The current manifests do not include an ingress controller/ALB integration,
  cloud IAM identity, or cloud log configuration. Those changes belong to the
  approved EKS deployment phase.

## Minimum services and cost controls

| Service | Purpose | Cost controls |
| --- | --- | --- |
| EKS | Managed Kubernetes control plane | Delete the cluster when not in use; control-plane billing continues while it exists. |
| EC2 worker node(s) | Run frontend and CPU inference pods | Start with one small general-purpose node; monitor memory pressure before sizing up. |
| ECR | Store frontend/backend images | Keep only necessary tags; configure lifecycle cleanup. |
| S3 | Private generated result images | Set retention/lifecycle rules and avoid unnecessary copies/requests. |
| ALB | Public HTTPS entry point | Create only for the cloud deployment; remove when the service is retired. |
| CloudWatch | Container/application logs and monitoring | Set log retention and avoid high-cardinality/custom metrics. |
| VPC networking | Isolate workloads and control routing | Evaluate NAT gateways carefully; use S3 gateway endpoint where it fits. |

AWS currently lists EKS standard Kubernetes support at **$0.10 per cluster-hour**
(about **$73 per 730-hour month**) and extended support at $0.60 per
cluster-hour. This is only the control-plane fee: worker EC2, EBS, load balancer,
NAT/data transfer, public IPv4, ECR, S3, and CloudWatch can add charges. AWS
documents NAT gateway hourly, per-GB processing, and data-transfer charges; its
Ohio example uses $0.045/hour plus $0.045/GB, and actual rates vary by region.
S3 charges depend on stored bytes, request types, retrievals, and transfer.
ALB billing includes load-balancer time and usage capacity. Use the AWS Pricing
Calculator with the chosen region and expected run time before provisioning.

For scale, AWS's public US East examples imply approximately **$73/month for the
EKS control plane, $61/month for one Linux `t3.large` worker, and $18/month for
one ALB before LCU usage**. That subtotal is around **$152/month** before EBS,
public IPv4, data transfer, ECR/S3 storage, and logs. A single NAT gateway in
AWS's Ohio example adds about **$33/month before data processing**; other regions
have different rates. For this Learner Lab, only `us-east-1` passed the
read-only service checks. See the [EKS pricing
page](https://aws.amazon.com/eks/pricing/), [EC2 On-Demand
pricing](https://aws.amazon.com/ec2/pricing/on-demand/), [ALB pricing](https://aws.amazon.com/elasticloadbalancing/pricing/),
and [VPC/NAT pricing](https://aws.amazon.com/vpc/pricing/).

## Prepared CloudFormation foundation

`aws/foundation.json` prepares two private ECR repositories, an encrypted S3
bucket with public access blocked and HTTPS-only access, and an unattached IAM
managed policy limited to the `results/` object prefix.
It creates no EKS cluster, EC2 instance, VPC, NAT gateway, or load balancer.
The stack `xbd-project-foundation` completed successfully in `us-east-1`.
Its outputs are:

- Backend ECR: `003863126465.dkr.ecr.us-east-1.amazonaws.com/xbd-monitoring-backend`
- Frontend ECR: `003863126465.dkr.ecr.us-east-1.amazonaws.com/xbd-monitoring-frontend`
- Private results bucket: `xbd-monitoring-003863126465-us-east-1-data`
- Scoped S3 policy: attached to no identity yet; use only with an EKS workload
  identity when that runtime is deployed.

The S3 bucket has AES-256 default encryption and all four S3 public-access
blocks enabled. ECR contains the `latest` backend and frontend images. Their
compressed image storage is about 0.39 GB combined; AWS ECR's published
US East example is $0.10/GB-month, so storage is roughly $0.04/month before any
free-tier eligibility. See the [ECR pricing page](https://aws.amazon.com/ecr/pricing/).

The API optionally mirrors generated images to S3 and falls back to S3 when a
local result image is missing. The EC2 container has `S3_BUCKET_NAME` set, and
its instance role can read and write the private bucket. The temporary
connectivity object was deleted after verification. The CloudFormation policy
output remains unattached; the demo currently uses the Academy `LabRole` from
its instance profile. For a production deployment, replace that shared lab
role with a dedicated least-privilege instance or workload role.

Cost-conscious development choices: no GPU, no RDS, no multi-AZ NAT gateway
design unless required, no public backend, no public S3, and no optional WAF or
custom domain in the first pass. A public EKS endpoint/ALB and internet-facing
networking still require deliberate security review.

## EKS deployment deferred for cost

The Learner Lab page showed a $50 budget. The current EC2 host costs about
$0.0418/hour for compute plus $0.005/hour for its public IPv4 address, roughly
$1.12 per 24 hours; its 20 GB gp3 volume is about $1.60/month. Data transfer is
additional. Stop it when it is not needed:

```powershell
aws ec2 stop-instances --profile xbd-project --region us-east-1 --instance-ids i-0caf405589e8652b8
```

The app will be offline while stopped, and the EBS volume remains billable. To
restart it, use `aws ec2 start-instances` with the same instance ID; the public
IP can change, so read the new address with `describe-instances`.

AWS charges $0.10 per EKS cluster-hour
on standard support, about $73 per 730-hour month, before worker instances,
networking, storage, or ingress. That control-plane fee alone exceeds the
displayed budget if left running for a full month. EKS was not created. Before
any cluster deployment, use the AWS Pricing Calculator for the expected run
time and include worker EC2, EBS, load balancing, NAT/endpoints, public IPv4,
ECR, S3, and CloudWatch. AWS pricing details are on the [EKS pricing
page](https://aws.amazon.com/eks/pricing/).

## EKS prerequisites and deferred actions

1. Refresh the temporary Learner Lab credentials when the current session
   expires. The profile's default region is `us-east-1`.
2. Review the Learner Lab budget and a run-time-specific EKS estimate.
3. When the budget supports it, create the EKS network/cluster and least-
   privilege workload identity, then apply cloud-adapted manifests and verify
   upload, inference, and result retrieval.

The AWS foundation, ECR image upload, EC2 deployment, and S3 access check are
complete. The EC2 app is currently running and incurs hourly compute and public
IPv4 charges until stopped.

### AWS Academy Learner Lab credentials

The AWS Academy/Learner Lab provides temporary CLI credentials for an active
lab session. In the Academy lab page, start the lab, open **AWS Details**, and
use its **AWS CLI** credential panel. Keep the access key, secret key, and
session token private: never paste them into chat, this project, or a command
that will be saved in shell history. Run
`aws/Configure-AwsAcademyProfile.ps1` from the project directory; it prompts
for all three values without echoing them, preserves other profiles, and writes
the temporary credentials under your Windows user profile (outside the project)
with region `us-east-1`. AWS CLI's credentials file is local plaintext, so use
only the temporary credentials from an active lab and refresh/remove them when
the lab expires. Then verify only the caller identity and region with:

```powershell
aws sts get-caller-identity --profile xbd-project --region us-east-1
aws configure get region --profile xbd-project
```

Learner Lab credentials expire when the lab session expires; refresh the
profile with the newly issued temporary credentials when needed. AWS CLI
supports session-token credentials and named profiles; see [temporary AWS CLI
environment credentials](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-envvars.html)
and [AWS CLI configuration files](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-files.html).

## Cleanup checklist for the future EKS deployment

Delete the Kubernetes namespace/workloads, ingress/ALB, EKS cluster and node
groups, ECR repositories/images, and S3 objects/bucket if no longer needed.
Also inspect for leftover NAT gateways, elastic IPs, public IPv4 addresses,
volumes/snapshots, and CloudWatch log groups. Verify in the AWS console or
resource APIs that these are removed; deleting an EKS cluster alone does not
necessarily remove every separately created network or storage resource.

## Sources

- [Amazon EKS pricing](https://aws.amazon.com/eks/pricing/)
- [Amazon EKS pricing FAQ](https://aws.amazon.com/eks/faqs/)
- [Amazon VPC pricing](https://aws.amazon.com/vpc/pricing/)
- [NAT gateway pricing guidance](https://docs.aws.amazon.com/vpc/latest/userguide/nat-gateway-pricing.html)
- [Elastic Load Balancing pricing](https://aws.amazon.com/elasticloadbalancing/pricing/)
- [Amazon S3 pricing](https://aws.amazon.com/s3/pricing/)
