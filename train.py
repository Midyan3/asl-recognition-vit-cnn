import torch.nn as nn
from tqdm import tqdm
import torch


class TrainForTransformer:

    def __init__(self, model, trainDataLoader, valDataLoader, device='cuda', saveModelPath='best_model.pth', saveHistoryPath='training_history.pth'):
        self.transformer = model
        self.model = model.getModel()
        self.trainDataLoader = trainDataLoader
        self.valDataLoader = valDataLoader
        self.device = device
        self.saveModelPath = saveModelPath
        self.saveHistoryPath = saveHistoryPath
        self.criterion = nn.CrossEntropyLoss()

        encoderParams = [param for name, param in self.model.named_parameters() if 'classifier' not in name]
        classifierParams = [param for name, param in self.model.named_parameters() if 'classifier' in name]

        self.optimizer = torch.optim.AdamW([
            {'params': encoderParams, 'lr': 1e-5},
            {'params': classifierParams, 'lr': 1e-3}
        ], weight_decay=1e-4)

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=10)
        self.scaler = torch.amp.GradScaler('cuda')
        self.bestAccuracy = 0.0

        self.history = {
            'trainLoss': [],
            'trainAcc': [],
            'valLoss': [],
            'valAcc': []
        }

    def trainOneEpoch(self, epoch):
        self.model.train()

        totalLoss = 0.0
        correct = 0
        total = 0

        for batchIdx, (images, labels) in enumerate(tqdm(self.trainDataLoader, desc=f"Epoch {epoch}")):
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                outputs = self.model(images)
                outputs = outputs.logits if hasattr(outputs, 'logits') else outputs
                loss = self.criterion(outputs, labels)

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            totalLoss += loss.item()

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

        self.scheduler.step()
        avgLoss = totalLoss / len(self.trainDataLoader)
        accuracy = correct / total
        return avgLoss, accuracy

    def validate(self):
        self.model.eval()

        correct = 0
        total = 0
        loss = 0.0

        with torch.no_grad():
            for images, labels in tqdm(self.valDataLoader, desc="Validating"):
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                outputs = outputs.logits if hasattr(outputs, 'logits') else outputs
                loss += self.criterion(outputs, labels).item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avgLoss = loss / len(self.valDataLoader)
        accuracy = correct / total
        return avgLoss, accuracy

    def train(self, numEpochs=10, freezeEpochs=5):
        self.transformer.freezeEncoder()
        print("Phase 1 - Training head only")

        for epoch in range(numEpochs):
            if epoch == freezeEpochs:
                self.transformer.unfreezeAll()
                print("Phase 2 - Training full model")

            trainLoss, trainAcc = self.trainOneEpoch(epoch)
            valLoss, valAcc = self.validate()

            if valAcc > self.bestAccuracy:
                self.bestAccuracy = valAcc
                torch.save(self.model.state_dict(), self.saveModelPath)
                print(f"New best model saved: {self.bestAccuracy:.4f}")

            print(f"Epoch {epoch} | Train Loss: {trainLoss:.4f} | Train Acc: {trainAcc:.4f} | Val Loss: {valLoss:.4f} | Val Acc: {valAcc:.4f} | Best: {self.bestAccuracy:.4f}")

            self.history['trainLoss'].append(trainLoss)
            self.history['trainAcc'].append(trainAcc)
            self.history['valLoss'].append(valLoss)
            self.history['valAcc'].append(valAcc)

        torch.save(self.history, self.saveHistoryPath)
