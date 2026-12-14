#!/bin/bash
# Re-run on the RunPod box after a pod restart. The container disk (home directory) is wiped on restart;
# /workspace (project, venv, deploy key, Hugging Face cache) persists.
#   ssh hdml 'bash /workspace/hdml/pod_setup.sh'
set -e
mkdir -p ~/.ssh && cp /workspace/.deploy_key ~/.ssh/deploy_key && chmod 600 ~/.ssh/deploy_key
cd /workspace/hdml
/workspace/venv/bin/pip install -q -r requirements.txt
/workspace/venv/bin/python -m ipykernel install --user --name hdml --display-name "Python (hdml)" --env HF_HOME /workspace/hf
/workspace/venv/bin/python -c "import torch, peft, holo; print('ready:', torch.__version__, torch.cuda.get_device_name(0))"
