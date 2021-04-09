from easydict import EasyDict as ed

config = ed({
    "save_checkpoint": True,
    "save_checkpoint_epochs": 1,
    "keep_checkpoint_max": 10000,
    "LR" : 0.001,
    "M_FOR_SRCUTINIZER" : 4,
    "K" : 6,
    "INPUT_SIZE" : (448, 448),  # (w, h)
    "WD" : 1e-4,
    "momentum" : 0.9,
    "num_epochs" : 200,
    "num_classes" : 200,
    "num_train_images" : 5994,
    "num_test_images" : 5794,
    "batch_size" : 8,
    "prefix": "ntsnet",
    "lossLogName":"loss.log"
})