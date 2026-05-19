from sklearn.metrics import classification_report, confusion_matrix
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

def evaluate(model, valLoader, device):
    model.eval()
    allPredictions = []
    allLabels = []

    with torch.no_grad():
        for images, labels in tqdm(valLoader, desc="Evaluating"):
            images = images.to(device)

            outputs = model(images)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            _, predicted = torch.max(logits, 1)

            allPredictions.extend(predicted.cpu().tolist())
            allLabels.extend(labels.tolist())
    
    return allLabels, allPredictions

def printReport(allLabels, allPredictions, classNames):
    print(classification_report(allLabels, allPredictions, target_names=classNames))

def plotConfusionMatrix(trueLabels, predLabels, classNames):
    cm = confusion_matrix(trueLabels, predLabels)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classNames, yticklabels=classNames, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()


if __name__ == '__main__':
    from dataset import getImagesAndLabels, getTransformations, splitDataset, ASLDatasetManager, getDataLoaders
    from config import *

    paths, labels, classIndexes = getImagesAndLabels(DATASET_PATH)
    _, valPaths, _, valLabels = splitDataset(paths, labels)
    _, valTransform = getTransformations()

    valDataset = ASLDatasetManager(valPaths, valLabels, valTransform)
    valLoader = getDataLoaders(None, valDataset, batchSize=BATCH_SIZE, numWorkers=NUM_WORKERS)[1]

    if MODEL_TYPE == ModelType.VIT:
        from transformer import Transformer
        modelWrapper = Transformer(numClasses=NUM_CLASSES, device=DEVICE, bestModelPath=BEST_MODEL_PATH)
    elif MODEL_TYPE == ModelType.CNN:
        from cnn import CNN
        modelWrapper = CNN(num_classes=NUM_CLASSES, device=DEVICE)
        modelWrapper.getModel().load_state_dict(torch.load(BEST_MODEL_PATH))

    model = modelWrapper.getModel()
    model.eval()

    classNames = list(classIndexes.keys())

    allPredictions, allLabels = evaluate(model, valLoader, DEVICE)
    printReport(allLabels, allPredictions, classNames)
    plotConfusionMatrix(allLabels, allPredictions, classNames)