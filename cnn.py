from torchvision import models
import torch


class CNN():

    def __init__(self, num_classes=29, device='cuda'):
        self.device = device
        self.model = models.efficientnet_b0(weights='IMAGENET1K_V1')
        self.model.classifier[1] = torch.nn.Linear(
            in_features=self.model.classifier[1].in_features,
            out_features=num_classes
        )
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