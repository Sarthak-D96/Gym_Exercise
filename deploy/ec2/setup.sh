#!/bin/sh
# One-time setup of a fresh Ubuntu 24.04 EC2 instance for GymRec. Run on the server:
#   sh deploy/ec2/setup.sh
set -e
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2 git
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"

# Building the image installs PyTorch, which needs more memory than a 2 GB instance has free.
if ! swapon --show | grep -q /swapfile; then
    sudo fallocate -l 4G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo swapon /swapfile
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

echo
echo "Done. Log out and SSH in again (so docker works without sudo), then:"
echo "  cd ~/Gym_Exercise/deploy/ec2 && cp .env.example .env && nano .env"
echo "  docker compose up -d --build"
