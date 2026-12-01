# Deployment

The bundle is a local/backend development starting point with real research inference. Environment setup, authentication and infrastructure still need to be configured on the destination. No cloud service is provisioned automatically.

Keep one controller worker per GPU queue. This implementation holds local operating-system locks and saves jobs to disk. Multiple Uvicorn workers are intentionally blocked by the queue-owner lock. Scaling to several GPUs/hosts requires a shared durable task queue, shared object storage, separate worker GPU allocation and per-user job authorization; do not launch more API replicas against the same local jobs folder as a substitute.

For a Windows GPU host, create the three worker environments, verify every model, start `Start_Backend.ps1`, and expose only an authenticated HTTPS reverse proxy. Keep the Python service bound to localhost when the reverse proxy is on the same host. Configure an OS service with a restart policy using your usual service manager. Use a writable runtime directory on persistent storage, not the model directory. Do not use `--reload` for deployed inference.

For AWS, host the FastAPI/GPU worker on GPU compute with a suitable NVIDIA driver and persistent disk. Keep the model bundle local to that compute instance or download it from a private model-artifact bucket before starting. An S3 static website can serve the built Flutter web frontend; S3 does not execute FastAPI or GPU inference. Use a separate HTTPS API URL in the frontend. Treat CloudFront/S3 CORS and API CORS as separate settings. No model weights should be public website assets.

Source deployments were Windows/Python 3.13. A Linux container or different CUDA/Python combination is not validated just because the model files are portable. Recreate the three dependency groups, use Linux interpreter paths in config/backend.json, and run integrity/model/API checks there. Framework-specific CUDA images and package wheels should be selected for the actual deployment driver; a generic Docker image is not supplied as a claim of tested compatibility.

Use environment-managed secrets for the API token, access-controlled job storage, upload limits, HTTPS and a retention policy. The current token grants access to all jobs in this single-user research service. A public multi-user app needs real user identity and ownership checks, rate limiting and operational monitoring before launch. Job cleanup is manual by design; remove only reviewed finished job folders after downloading needed results, while the server is stopped.

Official references checked while preparing these instructions:

- FastAPI worker/deployment concepts: https://fastapi.tiangolo.com/deployment/server-workers/
- AWS S3 static website hosting: https://docs.aws.amazon.com/AmazonS3/latest/userguide/WebsiteHosting.html
- GPU PyTorch installer: https://pytorch.org/get-started/locally/
- Paddle installation documentation: https://www.paddlepaddle.org.cn/install/quick

These links explain the platform roles. They do not verify a particular new machine or grant permission to replace its working framework installation.
