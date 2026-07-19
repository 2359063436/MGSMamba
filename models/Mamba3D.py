"""
Mamba3D: Enhancing Local Features for 3D Point Cloud Analysis via State Space Model.

Full implementation is available upon request or from the official repository.
"""
try:
    from knn_cuda import KNN
except ImportError:
    print("[Mamba3D] knn_cuda not installed. Please install: pip install knn-cuda")
    KNN = None
