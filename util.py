import matplotlib.pyplot as plt
import torch

def plotTrainingHistory(history):
    if type(history) == dict: 
        # for later use when I want to save the history in a file and load it later
        print("Using provided training history...")
    elif type(history) == str:
        print(f"Loading training history from {history}...")
        history = torch.load(history)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot(history['trainLoss'], label='Train Loss')
        axes[0].plot(history['valLoss'], label='Val Loss')
        axes[0].set_title('Loss Over Epochs')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[1].plot(history['trainAcc'], label='Train Acc')
        axes[1].plot(history['valAcc'], label='Val Acc')
        axes[1].set_title('Accuracy Over Epochs')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        plt.tight_layout()
        plt.show()