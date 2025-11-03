#!/bin/bash
set -e
cd /home/ubuntu
sudo chmod -R 777 cca/
cd /home/ubuntu/cca

aws secretsmanager get-secret-value --secret-id AIML/CCA --query 'SecretString' --output text  > /home/ubuntu/cca/.env

# Make sure python3-venv is installed
# sudo apt-get update -y
# sudo apt-get install -y python3-venv

# Create virtual environment
python3 -m venv venv

# Activate and install requirements
source venv/bin/activate
pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt
deactivate