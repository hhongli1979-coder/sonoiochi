"""
network settingd, used for train.py
"""
from easydict import EasyDict as edict

vnet_cfg = edict(
    {
        'dirTrainImage': '/root/vnet/promise12/TrainData/img',
        'dirTrainLabel': '/root/vnet/promise12/TrainData/gt',
        'dirTestImage': '',
        'dirTestLabel': '',
        'dirInferImage': '/root/vnet/promise12/TestData',
        'dirResult': 'results',
        'ckpt_path': "/root/vnet/results/vnet.promise12.20210621_1852/fold_0/ckpt/checkpoint_vnet-191_2.ckpt",
        'split_train_list': '/root/vnet/src/5_fold/0_train.csv',
        'split_test_list': '/root/vnet/src/5_fold/0_val.csv',
        'normDir': False,
        'using_transforms': False,

        'task': 'promise12',
        'fold': 0,
        'dstRes': [1, 1, 1.5],
        'VolSize': [128, 128, 64],

        'batch_size': 4,
        'epochs': 1000,
        'lr': 0.1,
        'weight_decay': 1e-4,
        'momentum': 0.99,
    }
)

transforms_train_config={
    'img': [
        {
            'name': 'RandomFlip'},
        {
            'name': 'RandomRotate90'},
        {
            'name': 'RandomRotate',
            'axes': [[1, 0]],
            'angle_spectrum': 30,
            'mode': 'reflect'},
        ],

    'mask': [
        {
            'name': 'RandomFlip'},
        {
            'name': 'RandomRotate90'},
        {
            'name': 'RandomRotate',
            'axes': [[1, 0]],
            'angle_spectrum': 30,
            'mode': 'reflect'},

    ]
}