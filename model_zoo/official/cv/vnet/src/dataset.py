import os
import mindspore.dataset as ds
import mindspore.dataset.vision.py_transforms as py_vision
from mindspore.dataset.transforms.py_transforms import Compose
from src.DataManager import DataManager
import numpy as np
from mindspore import Tensor
from mindspore import context
import mindspore

class TrainImagelist:
    def __init__(self, parameters):
        self.parameters = parameters
        dataManagerTrain = DataManager( self.parameters['split_train_list'],
                                        self.parameters['dirTrainImage'],
                                        self.parameters['dirTrainLabel'],
                                        self.parameters['dirResult'],
                                        self.parameters)

        dataManagerTrain.loadTrainingData()  
        self.train_images = dataManagerTrain.getNumpyImages()
        self.train_labels = dataManagerTrain.getNumpyGT()

    def __getitem__(self, index):
        img = None
        target = None

        keysImg = list(self.train_images.keys())
        keyslabel = list(self.train_labels.keys())

        img = self.train_images[keysImg[index]]
        img = np.expand_dims(img, axis=0)
        img = img.astype(np.float32)

        target = self.train_labels[keyslabel[index]]
        target = target.astype(np.float32)

        return img, target

    def __len__(self):
        return len(list(self.train_images.keys()))

class InferImagelist:
    def __init__(self, parameters):
        self.parameters = parameters
        self.dataManagerInfer = DataManager( self.parameters['split_test_list'],
                                             self.parameters['dirTrainImage'],
                                             self.parameters['dirTrainLabel'],
                                             self.parameters['dirResult'],
                                             self.parameters)

        self.dataManagerInfer.loadInferData() 
        self.infer_images = self.dataManagerInfer.getNumpyImages()

    def __getitem__(self, index):
        img = None

        keysImg = list(self.infer_images.keys())

        img = self.infer_images[keysImg[index]]
        img = np.expand_dims(img, axis=0)
        img = np.expand_dims(img, axis=0)
        img = img.astype(np.float32)

        return Tensor(img, mindspore.float32), keysImg[index]

    def __len__(self):
        return len(list(self.infer_images.keys()))


class randomlist:
    def __init__(self):
        self.len = 50


    def __getitem__(self, index):

        img = np.random.rand(1,128,128,64).astype(np.float32)
        target = np.random.randint(0,2,(128, 128, 64)).astype(np.float32)

        return img, target

    def __len__(self):
        return self.len

def create_dataset(mode, parameters, batch_size, num_of_workers=8, num_of_epoch=10):
    """
    create dataset for train or test
    """
    image_ops, shuffle, drop_last = None, None, None
    if mode == 'Train':
        shuffle = True
        drop_last = True

    else:
        shuffle = False
        drop_last = False

    dataset_generator = TrainImagelist(parameters)
    dataset = ds.GeneratorDataset(dataset_generator, ["image", "label"], shuffle=shuffle)

    dataset = dataset.batch(batch_size, num_parallel_workers=num_of_workers, drop_remainder=drop_last)
    dataset = dataset.repeat(num_of_epoch)

    return dataset


if __name__ == "__main__":
    from config import vnet_cfg as cfg
    import cv2
    context.set_context(mode=context.PYNATIVE_MODE, enable_auto_mixed_precision=True,
                        device_target='Ascend', save_graphs=False, device_id=2)

    dataset = create_dataset(mode='Train',
                             parameters=cfg,
                             batch_size=2,
                             num_of_workers=4,
                             num_of_epoch=1
                             )

    print('start')

    for data in dataset.create_dict_iterator():
        
        # for i in range(64):
        #     cv2.imwrite('/root/vnet/src/gt/'+str(i)+'.png', data['label'].asnumpy()[0,:,:,i]*255)

        # for i in range(64):
        #     cv2.imwrite('/root/vnet/src/img/'+str(i)+'.png', data['image'].asnumpy()[0,0,:,:,i]*255)
        # exit()
        print(data["image"].shape,data["image"].dtype)
        




