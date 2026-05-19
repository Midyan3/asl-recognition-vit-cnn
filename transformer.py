import torch
import os
from transformers import ViTForImageClassification


class Transformer:

    def __init__(self, numClasses=29, device='cuda', bestModelPath=None):
        self.device = device
        self.model = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            num_labels=numClasses,
            ignore_mismatched_sizes=True
        )
        if bestModelPath and os.path.exists(bestModelPath):
            self.model.load_state_dict(torch.load(bestModelPath, map_location=device))
            print(f"Loaded weights from {bestModelPath}")

        self.model.to(self.device)

    def freezeEncoder(self):
        for name, param in self.model.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False

    def unfreezeAll(self):
        for param in self.model.parameters():
            param.requires_grad = True

    def getModel(self):
        return self.model