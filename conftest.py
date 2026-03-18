# conftest.py — anchors pytest rootdir to repo root so that
# tests/test_integration_autograder.py can import train.py from root.

import torch
print(torch.__version__)
print("CUDA available:", torch.cuda.is_available())