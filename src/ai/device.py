import torch

def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("CUDA unavailable. Using CPU.")

    return device

DEVICE = get_device()