import os
import time
import numpy as np
import argparse

from mindspore import context, Tensor, nn, ops, load_param_into_net, load_checkpoint
import mindspore

from src.dataset import create_dataset_cifar10
from src.config import dcgan_cifar10_cfg as cfg
from src.generator import Generator
from src.discriminator import Discriminator
from src.cell import WithLossCellD, WithLossCellG
from src.dcgan import DCGAN

from sklearn import svm
from sklearn.preprocessing import StandardScaler
from joblib import dump, load
import scipy.io as scio


def verify_cifar10():
    label_path_train = "./preprocess_Result/cifar10_label_ids_train.npy"
    label_path_test = "./preprocess_Result/cifar10_label_ids_test.npy"
    label_set_train = np.load(label_path_train, allow_pickle=True)#(500,100)
    label_set_test = np.load(label_path_test, allow_pickle=True)
    # ds_train = create_dataset_cifar10(os.path.join("../cifar-10-batches-bin"),
    #                             num_parallel_workers=2, usage='train')
    # ds_test = create_dataset_cifar10(os.path.join("../cifar-10-batches-bin"),
    #                                   num_parallel_workers=2, usage='test')
    # data_loader_train = ds_train.create_dict_iterator(output_numpy=True)
    # data_loader_test = ds_test.create_dict_iterator(output_numpy=True)

    # label_set_train = []
    # for i, data in enumerate(data_loader_train):
    #     # print(data['image'].shape)
    #     labels = data['label']
    #     label_set_train.append(labels)
    #     print("==============train set over==============", i)
    #
    # label_set_test = []
    # for i, data in enumerate(data_loader_test):
    #     labels = data['label']
    #     label_set_test.append(labels)
    #     print("=============test set over===============", i)

    result_set_train = []
    for i in range(0, 500):
        result_file_train = './result_Files_train/dcgan_data_bs100_' + str(i) + "_train_0.bin"
        result = np.fromfile(result_file_train, dtype=np.float32).reshape(-1, 14336)#(100,14336)和label_set_train[i]对应
        result_set_train.append(result)#对应着label_set_train[i]

    result_set_train = np.array(result_set_train)#（500,100,14336） 和label_set_train(500,100)
    result_set_train = result_set_train.reshape(-1, 14336)
    # label_set_train = np.array(label_set_train)
    label_set_train = label_set_train.reshape(-1, 1)
    label_set_train = label_set_train.flatten()

    result_set_test = []
    for i in range(0, 100):
        result_file_test = './result_Files_test/dcgan_data_bs100_' + str(i) + "_test_0.bin"
        result = np.fromfile(result_file_test, dtype=np.float32).reshape(-1, 14336)
        result_set_test.append(result)
    result_set_test = np.array(result_set_test)
    result_set_test = result_set_test.reshape(-1, 14336)
    # label_set_test = np.array(label_set_test)
    label_set_test = label_set_test.reshape(-1, 1)
    label_set_test = label_set_test.flatten()
    #
    # print("============================400 per class")
    #
    # def get_uniform_dataset_from_each_class(x_set, y_set, n=400):
    #     NUM_OF_CLASSES = 10
    #     subsets = []
    #     for i in range(NUM_OF_CLASSES):
    #         sub_indices = np.nonzero((y_set == i))[0]
    #         random_indices = np.random.choice(sub_indices, n)
    #         subsets.extend(random_indices)
    #     np.random.shuffle(subsets)
    #     return x_set[subsets], y_set[subsets]
    #
    # result_set_train, label_set_train = get_uniform_dataset_from_each_class(result_set_train, label_set_train)
    print("result_set_train.shape: ", result_set_train.shape)
    print("label_set_train.shape: ", label_set_train.shape)
    #
    # result_set_test, label_set_test = get_uniform_dataset_from_each_class(result_set_test, label_set_test, n=80)
    print("result_set_test.shape: ", result_set_test.shape)
    print("label_set_test.shape: ", label_set_test.shape)

    print("============================standradScaler")
    standardScaler = StandardScaler()
    standardScaler.fit(result_set_train)
    result_set_train_standard = standardScaler.transform(result_set_train)
    standardScaler.fit(result_set_test)
    result_set_test_standard = standardScaler.transform(result_set_test)

    print("============================training")
    clf = svm.SVC(max_iter=-1)
    start = time.time()
    print("result_set_train.shape: ", result_set_train_standard.shape)
    print("label_set_train.shape: ", label_set_train.shape)#(50000,)
    clf.fit(result_set_train_standard, label_set_train)
    t = time.time() - start
    print("train time:", t)

    # print("============================saving")
    # dump(clf, './netD_cifar10_400_svm_10.pkl')
    # clf_store = load('./netD.pkl')

    print("============================testing")
    # Test on Training data
    print("result_set_test.shape: ", result_set_test_standard.shape)
    print("label_set_test.shape: ", label_set_test.shape)#(10000,)
    test_result = clf.predict(result_set_test_standard)
    accuracy = sum(test_result == label_set_test) / label_set_test.shape[0]
    print('Test accuracy: ', accuracy)
    # print(classification_report(test_y, test_result))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='image production training')
    parser.add_argument('--device_target', type=str, default='Ascend', choices=('Ascend', 'GPU'),
                        help='device where the code will be implemented (default: Ascend)')
    parser.add_argument('--device_id', type=int, default=0, help='device id of GPU or Ascend. (Default: 0)')
    args = parser.parse_args()
    device_target = args.device_target
    device_id = args.device_id
    context.set_context(mode=context.GRAPH_MODE, device_target=device_target, save_graphs=False, device_id=device_id)

    print("============================verify_cifar10")
    verify_cifar10()
    # print("============================verify_svhn")
    # verify_svhn(netD_trained)

