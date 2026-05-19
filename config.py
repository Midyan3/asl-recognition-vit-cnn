from enum import Enum

DATASET_PATH = "./ASL_Alphabet_Dataset/asl_alphabet_train"
NUM_CLASSES = 29
BATCH_SIZE = 32
NUM_WORKERS = 16
DEVICE = 'cuda'
NUM_EPOCHS = 10
FREEZE_EPOCHS = 3
BEST_MODEL_PATH = "best_model_cnn.pth"
SAVED_HISTORY_PATH = "training_history_cnn.pth"
class Mode(Enum):
    TRAIN = 1
    INFERENCE = 2
    SHOW_SAMPLES = 3
    DEBUG = 4

class ModelType(Enum):
    CNN = 1
    VIT = 2

MODEL_TYPE = ModelType.CNN

MODE = Mode.SHOW_SAMPLES
