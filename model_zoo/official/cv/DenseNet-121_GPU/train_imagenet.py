try:
    from moxing.framework import file
except:
    print('no modelarts env...')
from mindspore.train.serialization import save_checkpoint, export, load_checkpoint, load_param_into_net
from mindspore import Tensor
from mindspore.train.loss_scale_manager import FixedLossScaleManager
from mindspore.train.callback._callback import Callback
import os
import numpy as np
import time
import argparse
from mindspore import context
from mindspore.train.callback import LossMonitor
from mindspore.train import Model
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
import mindspore.nn as nn
from DenseNet import create_densenet121_K32_BC, create_densenet169_K32_BC, create_densenet201_K32_BC, create_densenet264_K32_BC
from dataset import create_imagenet_dataset
import math

os.system('df -hT')

# for cifar10 dataset
# def get_lr(lr,total_epoches,steps_per_epoch):
#    total_steps=total_epoches*steps_per_epoch
#    lr_divided_steps_1=(int)(total_steps*0.25)
#    lr_divided_steps_2=(int)(total_steps*0.5)
#    lr_divided_steps_3=(int)(total_steps*0.75)
#    lr_each_step=[]
#    for i in range(total_steps):
#        if i<lr_divided_steps_1:
#            lr_each_step.append(lr)
#        elif i>=lr_divided_steps_1 and i<lr_divided_steps_2:
#            lr_each_step.append(lr*0.1)
#        elif i>=lr_divided_steps_2 and i<lr_divided_steps_3:
#            lr_each_step.append(lr*0.1*0.1)
#        else:
#            lr_each_step.append(lr*0.1*0.1*0.1)
#    lr_each_step = np.array(lr_each_step).astype(np.float32)
#    return lr_each_step

# for imagenet dataset


def get_lr(lr, total_epoches, steps_per_epoch):
    lr_each_step = []
    for epoch in range(1, total_epoches+1):
        for step in range(1, steps_per_epoch+1):
            decay = math.floor((epoch - 1) / 30)
            new_lr = lr * math.pow(0.1, decay)
            lr_each_step.append(new_lr)
    lr_each_step = np.array(lr_each_step).astype(np.float32)
    return lr_each_step


class Val_Callback(Callback):
    def __init__(self, model, train_dataset, val_dataset, checkpoint_path, prefix, network, img_size, is_eval_train_dataset='False'):
        super(Val_Callback, self).__init__()
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.checkpoint_path = checkpoint_path
        self.max_val_acc = 0
        self.prefix = prefix
        self.network = network
        self.img_size = img_size
        self.is_eval_train_dataset = is_eval_train_dataset

    def epoch_end(self, run_context):
        if self.is_eval_train_dataset == 'True':
            start = time.time()
            train_result = self.model.eval(
                self.train_dataset, dataset_sink_mode=False)
            end = time.time()
            print("==========train metrics:"+str(train_result)+" use times:" +
                  str((end-start)*1000)+"ms=========================")
        start = time.time()
        val_result = self.model.eval(self.val_dataset, dataset_sink_mode=False)
        end = time.time()
        print("==========val metrics:"+str(val_result)+" use times:" +
              str((end-start)*1000)+"ms=========================")
        val_acc = val_result['top_1_accuracy']
        if val_acc > self.max_val_acc:
            print('=================save checkpoint....====================')
            self.max_val_acc = val_acc
            cb_params = run_context.original_args()
            epoch = cb_params.cur_epoch_num
            model_info = self.prefix+'_valacc'+str(val_acc)+'_epoch'+str(epoch)
            if self.checkpoint_path.startswith('s3://') or self.checkpoint_path.startswith('obs://'):
                save_path = '/cache/save_model/'
            else:
                save_path = self.checkpoint_path
            save_path = os.path.join(save_path, model_info)
            # 保存checkpoint文件
            ckpt_path = os.path.join(save_path, 'checkpoint')
            if not os.path.exists(ckpt_path):
                os.makedirs(ckpt_path)
            ckpt_file = os.path.join(ckpt_path, 'model_checkpoint.ckpt')
            save_checkpoint(cb_params.train_network, ckpt_file)
            # 定义模型输入shape
            input = np.random.uniform(
                0.0, 1.0, size=[1, 3, self.img_size, self.img_size]).astype(np.float32)
            # 导出ONNX格式的模型
            onnx_path = os.path.join(save_path, 'onnx')
            if not os.path.exists(onnx_path):
                os.makedirs(onnx_path)
            onnx_file = os.path.join(onnx_path, 'model.onnx')
            export(self.network, Tensor(input),
                   file_name=onnx_file, file_format='ONNX')
            # 导出AIR格式文件,AIR格式只有在Ascend环境下才能导出
            if context.get_context('device_target') == 'Ascend':
                air_path = os.path.join(save_path, 'air')
                if not os.path.exists(air_path):
                    os.makedirs(air_path)
                air_file = os.path.join(air_path, 'model.air')
                export(self.network, Tensor(input),
                       file_name=air_file, file_format='AIR')
            # 导出MINDIR格式文件
            mindir_path = os.path.join(save_path, 'mindir')
            if not os.path.exists(mindir_path):
                os.makedirs(mindir_path)
            mindir_file = os.path.join(mindir_path, 'model.mindir')
            export(self.network, Tensor(input),
                   file_name=mindir_file, file_format='MINDIR')
            if self.checkpoint_path.startswith('s3://') or self.checkpoint_path.startswith('obs://'):
                file.copy_parallel(save_path, os.path.join(
                    self.checkpoint_path, model_info))
            print('==============save checkpoint finished===================')
        print(f'The best accuracy is {self.max_val_acc}')


class PerformanceCallback(Callback):
    """
    Training performance callback.

    Args:
        batch_size (int): Batch number for one step.
    """

    def __init__(self, batch_size, step_size):
        super(PerformanceCallback, self).__init__()
        self.batch_size = batch_size
        self.step_size = step_size
        self.last_step = 0
        self.epoch_begin_time = 0
        self.start_time = 0
        self.avg = 1.1

    def epoch_begin(self, run_context):
        self.t1 = time.time()

    def epoch_end(self, run_context):
        params = run_context.original_args()
        self.t2 = time.time()
        cost_time = self.t2 - self.t1
        print(f'epoch {params.cur_epoch_num} cost time = {cost_time} s, '
              f'one step time: {1000*cost_time/self.step_size} ms\n')

    def step_begin(self, run_context):
        if self.start_time == 0:
            self.start_time = time.time()
        self.epoch_begin_time = time.time()

    def step_end(self, run_context):
        params = run_context.original_args()
        self.epoch_end_time = time.time()
        cost_time = self.epoch_end_time - self.epoch_begin_time
        train_steps = params.cur_step_num - self.last_step
        self.avg = self.avg*0.99+cost_time*0.01

        if params.cur_step_num % 200 == 0:
            print(f'epoch {params.cur_epoch_num} cost time = {cost_time}, train step num: {train_steps}, '
                  f'one step time: {1000*cost_time/train_steps} ms, avg: {1000*self.avg/train_steps} ms '
                  f'train samples per second of cluster: {train_steps*self.batch_size/self.avg:.1f}\n')
        self.last_step = run_context.original_args().cur_step_num


def train(args, network, local_data_path):
    train_dataset = create_imagenet_dataset(local_data_path,
                                            True,
                                            batch_size=args.batch_size,
                                            img_size=args.img_size)
    val_dataset = create_imagenet_dataset(local_data_path,
                                          False,
                                          batch_size=args.batch_size,
                                          img_size=args.img_size)
    step_size = train_dataset.get_dataset_size()
    print(f'step_size:{step_size}')

    # learning rate setting
    lr = args.init_lr
    lr = get_lr(lr, args.epoch_size, step_size)
    lr = Tensor(lr)

    # define the loss function
    net_loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')

    # define the optimizer
    if args.optimizer == 'SGD':
        net_opt = nn.SGD(network.trainable_params(), lr, args.momentum,
                         weight_decay=args.weight_decay, nesterov=True, loss_scale=1024)
    elif args.optimizer == 'Momentum':
        net_opt = nn.Momentum(network.trainable_params(), lr, args.momentum,
                              weight_decay=args.weight_decay, use_nesterov=True, loss_scale=1024)
    elif args.optimizer == 'RMSProp':
        net_opt = nn.RMSProp(network.trainable_params(), lr, momentum=args.momentum,
                             epsilon=1.0, weight_decay=args.weight_decay, loss_scale=1024)

    # group layers into an object with training and evaluation features
    loss_scale = FixedLossScaleManager(1024, drop_overflow_update=False)
    model = Model(network, net_loss, net_opt, metrics={
                  'loss', 'top_1_accuracy', 'top_5_accuracy'}, amp_level=args.amp_level, loss_scale_manager=loss_scale)

    print("============== Starting Training ==============")
    loss_cb = LossMonitor()
    performance_cb = PerformanceCallback(args.batch_size, step_size)
    val_callback = Val_Callback(model, train_dataset, val_dataset, args.train_url, prefix=args.architecture,
                                network=network, img_size=args.img_size, is_eval_train_dataset=args.is_eval_train_dataset)
    callbacks = [loss_cb, performance_cb, val_callback]

    model.train(args.epoch_size, train_dataset,
                callbacks=callbacks, dataset_sink_mode=False)


def test(args, network, local_data_path):
    print("============== Starting eval ==============")
#    label_txt_path = os.path.join(local_data_path, 'val/label.txt')
#    list_label_names = []
#    with open(label_txt_path, 'r') as f:
#        for line in f:
#            if line.strip():
#                list_label_names.append(line.strip())
#    list_label_names = np.array(list_label_names)
    val_dataset = create_imagenet_dataset(local_data_path,
                                          False,
                                          batch_size=args.batch_size,
                                          img_size=args.img_size)
    model = Model(network, amp_level=args.amp_level)

#    predict_labels = []
    total_count = 0
    correct_count = 0
    correct_count_top5 = 0
    start = time.time()
    batch_num = 0
    for data in val_dataset:
        batch_num += 1
        batch_start = time.time()
        batch_data = data[0]
        batch_label = data[1]
        batch_results = model.predict(batch_data)
        batch_label = batch_label.asnumpy()
        batch_results = batch_results.asnumpy()

        batch_results_1 = np.argmax(batch_results, axis=1)
        for i in range(len(batch_results_1)):
            batch_results[i, batch_results_1[i]] = -1000000

        batch_results_2 = np.argmax(batch_results, axis=1)
        for i in range(len(batch_results_2)):
            batch_results[i, batch_results_2[i]] = -1000000

        batch_results_3 = np.argmax(batch_results, axis=1)
        for i in range(len(batch_results_3)):
            batch_results[i, batch_results_3[i]] = -1000000

        batch_results_4 = np.argmax(batch_results, axis=1)
        for i in range(len(batch_results_4)):
            batch_results[i, batch_results_4[i]] = -1000000

        batch_results_5 = np.argmax(batch_results, axis=1)

#        for label in list_label_names[batch_results_1]:
#            predict_labels.append(label)
        total_count += len(batch_results_1)
        correct_count += np.sum(batch_results_1 == batch_label)
        correct_count_top5 += np.sum(batch_results_1 == batch_label)+np.sum(batch_results_2 == batch_label)+np.sum(
            batch_results_3 == batch_label)+np.sum(batch_results_4 == batch_label)+np.sum(batch_results_5 == batch_label)
        batch_end = time.time()
        print(
            f'====================Batch {batch_num} use time:{(batch_end-batch_start)*1000}ms=============================')
    end = time.time()
    print(f'=============use time {(end-start)*1000}ms================')

    if args.train_url.startswith('s3://') or args.train_url.startswith('obs://'):
        save_result_path = os.path.join(local_data_path, 'eval_result')
    else:
        save_result_path = args.train_url
    if not os.path.exists(save_result_path):
        os.makedirs(save_result_path)
#    infer_results = os.path.join(save_result_path, 'infer_results.txt')
#    with open(infer_results, 'w') as f:
#        for label in predict_labels:
#            f.write(label+'\n')
    print(f'top_1_accuracy:{correct_count/total_count}')
    print(f'top_5_accuracy:{correct_count_top5/total_count}')
    eval_result = os.path.join(save_result_path, 'eval_result.txt')
    with open(eval_result, 'w') as f:
        f.write(f'top_1_accuracy:{correct_count/total_count}\n')
        f.write(f'top_5_accuracy:{correct_count_top5/total_count}')
    if args.train_url.startswith('s3://') or args.train_url.startswith('obs://'):
        file.copy_parallel(save_result_path, args.train_url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MindSpore DenseNet Train')
    parser.add_argument('--device_target', type=str, default="GPU", choices=['Ascend', 'GPU', 'CPU'],
                        help='device where the code will be implemented (default: CPU)')
    parser.add_argument('--local_data_root', default='/cache/',
                        help='a directory used for transfer data between local path and OBS path')
    parser.add_argument('--data_url', type=str, default="",
                        help='the training data path')
    parser.add_argument('--train_url', type=str, default="",
                        help='the path to save training outputs')
    parser.add_argument('--data_format', type=str,
                        default="tar.gz", help='tar.gz ,zip or dir')
    parser.add_argument('--epoch_size', type=int, default=120, help='')
    parser.add_argument('--batch_size', type=int, default=256, help='')
    parser.add_argument('--init_lr', type=float, default=0.1, help='')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='')
    parser.add_argument('--momentum', type=float, default=0.9, help='')
    parser.add_argument('--img_size', type=int, default=224, help='')
    parser.add_argument('--num_classes', type=int, default=1000, help='')
    parser.add_argument('--conv2d_keep_prob', type=float, default=1.0, help='')
    parser.add_argument('--architecture', type=str, default="DenseNet-121",
                        help='model architecture:DenseNet-121,DenseNet-169,DenseNet-201,DenseNet-264')
    parser.add_argument('--is_eval_train_dataset',
                        type=str, default='False', help='')
    parser.add_argument('--amp_level', type=str, default='O0', help='')
    parser.add_argument('--optimizer', type=str,
                        default='SGD', help='SGD,Momentum,RMSProp')
    parser.add_argument('--load_weight', type=str, default='', help='')
    parser.add_argument('--no_top', type=str, default='False', help='')
    parser.add_argument('--eval', type=str, default='False', help='')
    args = parser.parse_args()

    context.set_context(mode=context.GRAPH_MODE,
                        device_target=args.device_target)
    context.set_context(enable_graph_kernel=True)

    if args.load_weight.startswith('s3://') or args.load_weight.startswith('obs://'):
        load_weight_path = os.path.join(
            args.local_data_root, 'weights/weight.ckpt')
    else:
        load_weight_path = args.load_weight

    if args.load_weight.startswith('s3://') or args.load_weight.startswith('obs://'):
        file.copy_parallel(args.load_weight, load_weight_path)

    if args.data_url.startswith('s3://') or args.data_url.startswith('obs://'):
        start = time.time()
        print('start copy data...')
        local_data_path = os.path.join(args.local_data_root, 'data')
        file.copy_parallel(args.data_url, local_data_path+'/val' if args.eval ==
                           'True' and args.data_format != 'zip' and args.data_format != 'tar.gz' else local_data_path)
        end = time.time()
        print(f'copy data finished,use time{end-start}s')
    else:
        local_data_path = args.data_url

    if args.data_format == 'tar.gz':
        start = time.time()
        print('start decompression imagenet tar.gz...')
        os.chdir(local_data_path)
        os.system('cat imagenet.tar.gza*|tar -zx')
        local_data_path = os.path.join(local_data_path, 'imagenet_original')
        end = time.time()
        print(f'decompression imagenet tar.gz finished,use time{end-start}s')
    elif args.data_format == 'zip':
        start = time.time()
        print('start decompression imagenet zip...')
        os.chdir(local_data_path)
        os.system('unzip val.zip ')
        end = time.time()
        print(f'decompression imagenet zip finished,use time{end-start}s')

    # create the network
    if args.architecture == 'DenseNet-121':
        network = create_densenet121_K32_BC(
            num_classes=args.num_classes, conv2d_keep_prob=args.conv2d_keep_prob)
    elif args.architecture == 'DenseNet-169':
        network = create_densenet169_K32_BC(
            num_classes=args.num_classes, conv2d_keep_prob=args.conv2d_keep_prob)
    elif args.architecture == 'DenseNet-201':
        network = create_densenet201_K32_BC(
            num_classes=args.num_classes, conv2d_keep_prob=args.conv2d_keep_prob)
    elif args.architecture == 'DenseNet-264':
        network = create_densenet264_K32_BC(
            num_classes=args.num_classes, conv2d_keep_prob=args.conv2d_keep_prob)

    if args.load_weight != '' and args.load_weight != 'None' and args.load_weight is not None:
        param_dict = load_checkpoint(load_weight_path)
        if args.no_top == 'True':
            param_dict.pop('fc.weight')
            param_dict.pop('fc.bias')
            param_dict.pop('accum.fc.weight')
            param_dict.pop('accum.fc.bias')
            param_dict.pop('stat.fc.weight')
            param_dict.pop('stat.fc.bias')
        load_param_into_net(network, param_dict)

    print(f'args.eval:{args.eval}')
    if args.eval == 'False':
        print(f'args.eval:{args.eval}')
        train(args, network, local_data_path)
    elif args.eval == 'True':
        test(args, network, local_data_path)
