"""After the OS isolation gate, exercise the exact stack and NCCL inside it."""
from pathlib import Path

import h5py
import pandas
import torch
import torchvision
import transformers


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


require(torch.__version__ == '2.2.2+cu121' and torch.version.cuda == '12.1', 'wrong CUDA/PyTorch build')
require(transformers.__version__ == '4.30.2' and pandas.__version__ == '1.5.3', 'wrong native dependencies')
require(torchvision.__version__.split('+')[0] == '0.17.2' and h5py.__version__ == '3.10.0', 'wrong vision/HDF5 stack')
require(Path(torch.__file__).resolve().is_relative_to(Path('/opt/scot/base-packages')), 'expected original torch')
require(torch.cuda.device_count() == 1 and 'L40S' in torch.cuda.get_device_name(0), 'wrong GPU allocation')
require(torch.cuda.is_bf16_supported(), 'BF16 unavailable')
torch.distributed.init_process_group('nccl')
try:
    x = torch.ones((16, 16), device='cuda', dtype=torch.bfloat16)
    y = x @ x
    torch.distributed.all_reduce(y)
    require(y[0, 0].item() == 16, 'BF16/NCCL proof failed')
finally:
    torch.distributed.destroy_process_group()
print('GPU_PROBE_OK:', torch.cuda.get_device_name(0), 'BF16/NCCL', flush=True)
