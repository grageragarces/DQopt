module add Python3/3.11.2 cuda/12.4.1 cudnn/v8.9.7
export XLA_FLAGS=--xla_gpu_cuda_data_dir=/opt/common/cuda/cuda-12.4.1
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
cd experiments
python3 benchmark.py
