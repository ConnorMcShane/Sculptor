import sys

import torch
from safetensors.torch import save_file


source, destination = sys.argv[1:3]
state = torch.load(source, map_location="cpu", weights_only=True)
save_file(state, destination)