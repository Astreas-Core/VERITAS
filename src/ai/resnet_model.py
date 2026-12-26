import torch
import torchvision.models as models

from src.ai.device import DEVICE


def load_resnet():

    weights = models.ResNet18_Weights.DEFAULT

    model = models.resnet18(weights=weights)

    model = model.to(DEVICE)

    model.eval()

    return model


if __name__ == "__main__":

    model = load_resnet()

    print("VERITAS ResNet-18 loaded successfully!")
    print("Device:", next(model.parameters()).device)