import torch
import cv2
from transformer import Transformer
from dataset import (getImagesAndLabels, getTransformations,
                     splitDataset, ASLDatasetManager, getDataLoaders)
from train import TrainForTransformer
from config import *
from util import *
from torchvision import models
from cnn import *
from handDetection import HandDetector

if __name__ == '__main__':
    if MODE == Mode.TRAIN:
        paths, labels, classIndexes = getImagesAndLabels(DATASET_PATH)
        trainPaths, valPaths, trainLabels, valLabels = splitDataset(paths, labels)
        trainTransform, valTransform = getTransformations()

        trainDataset = ASLDatasetManager(trainPaths, trainLabels, trainTransform)
        valDataset = ASLDatasetManager(valPaths, valLabels, valTransform)

        trainLoader, valLoader = getDataLoaders(trainDataset, valDataset,
                                                batchSize=BATCH_SIZE,
                                                numWorkers=NUM_WORKERS)

        if MODEL_TYPE == ModelType.VIT:
            model = Transformer(numClasses=NUM_CLASSES, device=DEVICE)
        elif MODEL_TYPE == ModelType.CNN:
            model = CNN(num_classes=NUM_CLASSES, device=DEVICE)

        trainer = TrainForTransformer(model=model,
                                    trainDataLoader=trainLoader,
                                    valDataLoader=valLoader,
                                    device=DEVICE,
                                    saveModelPath=BEST_MODEL_PATH,
                                    saveHistoryPath=SAVED_HISTORY_PATH)
        trainer.train(numEpochs=NUM_EPOCHS, freezeEpochs=FREEZE_EPOCHS)

    elif MODE == Mode.INFERENCE:
        _, _, classIndexes = getImagesAndLabels(DATASET_PATH)
        idxToClass = {idx: cls for cls, idx in classIndexes.items()}
        _, valTransform = getTransformations()

        if MODEL_TYPE == ModelType.VIT:
            modelWrapper = Transformer(numClasses=NUM_CLASSES, device=DEVICE, bestModelPath=BEST_MODEL_PATH)
        elif MODEL_TYPE == ModelType.CNN:
            modelWrapper = CNN(num_classes=NUM_CLASSES, device=DEVICE)
            modelWrapper.getModel().load_state_dict(torch.load(BEST_MODEL_PATH))

        model = modelWrapper.getModel()
        model.eval()

        cap = cv2.VideoCapture(0)
        print("Starting inference — press Q to quit")
        detector = HandDetector()
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            crop = detector.getCrop(frame)
            if crop is None:
                cv2.imshow('ASL Recognition', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            rgbFrame = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            transformed = valTransform(image=rgbFrame)
            inputTensor = transformed['image'].unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                outputs = model(inputTensor)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                probabilities = torch.softmax(logits, dim=1)
                topProbs, topIndices = torch.topk(probabilities, k=3)

            for i in range(3):
                className = idxToClass[topIndices[0][i].item()]
                confidence = topProbs[0][i].item() * 100
                text = f"{i+1}. {className}: {confidence:.1f}%"
                cv2.putText(frame, text, (10, 40 + i * 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.imshow('ASL Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
    elif MODE == Mode.SHOW_SAMPLES:
        plotTrainingHistory(SAVED_HISTORY_PATH)

    elif MODE == Mode.DEBUG:
        model = models.efficientnet_b0(weights='IMAGENET1K_V1')

        for name, param in model.named_parameters():
            print(name, param)