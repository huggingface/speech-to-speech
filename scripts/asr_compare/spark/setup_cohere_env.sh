#!/bin/bash
cd ~/mb-work/cohere-vs-nemotron-asr && source env.sh
set -x
uv venv --python 3.12 venv-cohere
uv pip install --python venv-cohere/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cu130
uv pip install --python venv-cohere/bin/python "transformers[audio] @ git+https://github.com/huggingface/transformers" soundfile librosa httpx jiwer accelerate
venv-cohere/bin/python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), transformers.__version__)"
echo SETUP DONE
