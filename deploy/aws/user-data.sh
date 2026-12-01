#!/bin/bash
set -euxo pipefail
exec > >(tee -a /var/log/scenetext-bootstrap.log | logger -t scenetext-bootstrap -s 2>/dev/console) 2>&1

BUCKET="scenetext-backend-528847739730-ap-south-1"
ROOT="/opt/scenetext"
REGION="ap-south-1"

dnf install -y python3.12 python3.12-pip git
mkdir -p "$ROOT"

until aws s3api head-object --bucket "$BUCKET" --key bundle/READY --region "$REGION" >/dev/null 2>&1; do
  echo "Waiting for bundle upload..."
  sleep 30
done

aws s3 sync "s3://$BUCKET/bundle/backend" "$ROOT/backend" --region "$REGION"
aws s3 sync "s3://$BUCKET/bundle/config" "$ROOT/config" --region "$REGION"
aws s3 sync "s3://$BUCKET/bundle/environments" "$ROOT/environments" --region "$REGION"
aws s3 sync "s3://$BUCKET/bundle/models" "$ROOT/models" --region "$REGION"
aws s3 cp "s3://$BUCKET/bundle/backend-linux.json" "$ROOT/config/backend.json" --region "$REGION"

mkdir -p "$ROOT/environments/runtimes" "$ROOT/runtime/jobs"
python3.12 -m venv "$ROOT/environments/runtimes/api"
python3.12 -m venv "$ROOT/environments/runtimes/torch"
python3.12 -m venv "$ROOT/environments/runtimes/paddle"
"$ROOT/environments/runtimes/api/bin/pip" install --upgrade pip
"$ROOT/environments/runtimes/torch/bin/pip" install --upgrade pip
"$ROOT/environments/runtimes/paddle/bin/pip" install --upgrade pip
"$ROOT/environments/runtimes/api/bin/pip" install -r "$ROOT/environments/requirements-api.txt"
"$ROOT/environments/runtimes/torch/bin/pip" install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"$ROOT/environments/runtimes/torch/bin/pip" install -r "$ROOT/environments/requirements-torch.txt"
"$ROOT/environments/runtimes/paddle/bin/pip" install paddlepaddle
"$ROOT/environments/runtimes/paddle/bin/pip" install -r "$ROOT/environments/requirements-paddle.txt"

cat > /etc/systemd/system/scenetext.service <<EOF
[Unit]
Description=SceneText Consensus API
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=$ROOT
Environment=SCENE_TEXT_S3_BUCKET=$BUCKET
Environment=SCENE_TEXT_S3_PREFIX=scene-text
Environment=SCENE_TEXT_S3_URL_TTL=3600
Environment=SCENE_TEXT_PADDLE_DEVICE=cpu
Environment=SCENE_TEXT_CONFIG=$ROOT/config/backend.json
ExecStart=$ROOT/environments/runtimes/api/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now scenetext.service
touch "$ROOT/runtime/jobs/BOOTSTRAP_COMPLETE"
