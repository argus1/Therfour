#!/usr/bin/env bash
# Cloud-init user data for a NEW, isolated Ubuntu GPU evaluation host only.
# No model pulls, license acceptance, application secrets, or public listeners.
set -euo pipefail
exec > >(tee -a /var/log/therfour-eval-bootstrap.log) 2>&1

install -d -o ubuntu -g ubuntu /opt/therfour-eval/{evidence,models,cache,work}
date --iso-8601=seconds > /opt/therfour-eval/evidence/bootstrap-started.txt

# Stop (do not terminate) this On-Demand instance after four hours. The launch
# configuration must set InstanceInitiatedShutdownBehavior=stop. This transient
# timer is a first-boot guard; explicitly re-arm it when restarting the host.
systemd-run --unit=therfour-budget-stop --on-active=4h /usr/sbin/shutdown -h now

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
    ca-certificates curl git jq python3-venv ffmpeg

# The selected AWS Deep Learning Base OSS Driver AMI supplies the NVIDIA driver,
# container runtime, and Docker. Fail visibly rather than replacing that stack.
nvidia-smi
docker version
nvidia-ctk --version
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker
systemctl enable --now snap.amazon-ssm-agent.amazon-ssm-agent.service

nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,driver_version \
    --format=csv > /opt/therfour-eval/evidence/host-gpu.csv
{
    date --iso-8601=seconds
    uname -srmo
    free -h
    df -h /
    docker version --format '{{.Server.Version}}'
    nvidia-ctk --version
    systemctl list-timers therfour-budget-stop.timer --no-pager
} > /opt/therfour-eval/evidence/host-runtime.txt
chown -R ubuntu:ubuntu /opt/therfour-eval
date --iso-8601=seconds > /opt/therfour-eval/evidence/bootstrap-complete.txt