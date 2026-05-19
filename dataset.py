import os
import cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ASLDatasetManager(Dataset):

    def __init__(self, imagesPath, labels, transform=None):
        self.image_paths = imagesPath
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']

        label = self.labels[idx]
        return image, label


def getImagesAndLabels(datasetPath):
    classes = sorted(os.listdir(datasetPath))
    classIndexes = {className: idx for idx in range(len(classes)) for className in [classes[idx]]}
    imagesPath = []
    labels = []

    for className in classes:
        classPath = os.path.join(datasetPath, className)
        if not os.path.isdir(classPath):
            continue
        for imageName in os.listdir(classPath):
            imagePath = os.path.join(classPath, imageName)
            imagesPath.append(imagePath)
            labels.append(classIndexes[className])

    return imagesPath, labels, classIndexes

def getTransformations():
    trainTransform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), # Specific to ImageNet. Note to self: ASL dataset may have different mean and std, consider calculating them for better performance.
        ToTensorV2()
    ])

    valTransform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    return trainTransform, valTransform

def splitDataset(paths, labels, testSize=0.2, randomState=18):
    trainPaths, valPaths, trainLabels, valLabels = train_test_split(
        paths, labels, test_size=testSize, random_state=randomState, stratify=labels
    )
    return trainPaths, valPaths, trainLabels, valLabels

def getDataLoaders(trainDataset, valDataset, batchSize=32, numWorkers=4):
    valLoader = DataLoader(
        valDataset,
        batch_size=batchSize,
        shuffle=False,
        num_workers=numWorkers,
        pin_memory=True
    )

    if trainDataset is None:
        return None, valLoader

    trainLoader = DataLoader(
        trainDataset,
        batch_size=batchSize,
        shuffle=True,
        num_workers=numWorkers,
        pin_memory=True
    )

    return trainLoader, valLoader


