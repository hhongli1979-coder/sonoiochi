import argparse
import os
import time

from MODELS.model_resnet import ResidualNet
from dataset import create_imagenet_dataset,get_device_info
from mindspore.train.serialization import load_checkpoint, load_param_into_net
import numpy as np
import math
from mindspore import context
from mindspore.train.model import ParallelMode
from mindspore.communication import init
from mindspore.train import Model
from mindspore.train.callback import LossMonitor
from mindspore import Tensor
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
import mindspore.nn as nn

from call_backs import PerformanceCallback,Val_Callback

parser = argparse.ArgumentParser(description='Mindspore Resnet_cbam ImageNet Training')
parser.add_argument('--device_target', type=str, default="Ascend", choices=['Ascend', 'GPU', 'CPU'],
                       help='device where the code will be implemented (default: CPU)')
parser.add_argument('--data', metavar='DIR',
                    help='path to dataset')
parser.add_argument('--arch', '-a', metavar='ARCH', default='resnet',
                    help='' )
parser.add_argument('--img_size', default=224, type=int,
                    help='')
parser.add_argument('--depth', default=50, type=int, metavar='D',
                    help='model depth')
parser.add_argument('--epochs', default=90, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('-b', '--batch_size', default=256, type=int,
                    metavar='N', help='mini-batch size (default: 256)')
parser.add_argument('--lr', '--learning-rate', default=0.1, type=float,
                    metavar='LR', help='initial learning rate')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--weight_decay', '--wd', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument("--prefix", type=str, required=True, metavar='PFX', help='prefix for logging & checkpoint saving')
parser.add_argument('--evaluate', dest='evaluate', action='store_true', help='evaluation only')
parser.add_argument('--att-type', type=str, choices=['BAM', 'CBAM'], default=None)
parser.add_argument('--amp_level', type=str, default='O3', help='')
parser.add_argument('--is_eval_train_dataset', type=str, default='False', help='')
best_prec1 = 0

if not os.path.exists('./checkpoints'):
    os.mkdir('./checkpoints')

def main():
    global args, best_prec1
    global viz, train_lot, test_lot
    args = parser.parse_args()
    print ("args", args)
    
    device_id,device_num=get_device_info()
    print(f'device_id:{device_id}')
    print(f'device_num:{device_num}')
    args.batch_size=math.floor(args.batch_size/device_num)
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
    context.set_context(device_id=device_id)
    context.set_context(enable_graph_kernel=True)
    if device_num > 1:
        init()
        context.set_auto_parallel_context(device_num=device_num,
                                          parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True)

    # create model
    if args.arch == "resnet":
        network = ResidualNet('ImageNet', args.depth, 1000, args.att_type )
        print_trainable_params_count(network)

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            param_dict = load_checkpoint(args.resume)
            load_param_into_net(network, param_dict)
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            
    if args.evaluate:
        validate(args,network,device_num,device_id)
    else:
        train(args,network,device_num,device_id)

def train(args,network,device_num,device_id):
    train_dataset = create_imagenet_dataset(args.data,
                                            True,
                                            batch_size=args.batch_size,
                                            img_size=args.img_size)
    val_dataset = create_imagenet_dataset(args.data,
                                          False,
                                          batch_size=args.batch_size,
                                          img_size=args.img_size)

    step_size=train_dataset.get_dataset_size()
    print(f'step_size:{step_size}')
    
    # learning rate setting
    lr = args.lr
    lr=get_lr(lr,args.epochs,step_size)
    lr = Tensor(lr)
    
    # define the loss function
    net_loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    
    # define the optimizer
    net_opt=nn.SGD(network.trainable_params(), lr, args.momentum,weight_decay=args.weight_decay)
    
    model = Model(network, net_loss, net_opt, metrics={'loss','top_1_accuracy','top_5_accuracy'},amp_level=args.amp_level)

    print("============== Starting Training ==============")
    if device_num==1 or device_id==0:
        loss_cb=LossMonitor()
        performance_cb = PerformanceCallback(args.batch_size,step_size)
        val_callback=Val_Callback(model,train_dataset,val_dataset,args.data,prefix=args.prefix,network=network,img_size=args.img_size,is_eval_train_dataset=args.is_eval_train_dataset)
        callbacks=[loss_cb,performance_cb,val_callback]
    else:
        callbacks=[]
    model.train(args.epochs, train_dataset, callbacks=callbacks, dataset_sink_mode=True)

def validate(args,network,device_num,device_id):
    if device_num==1 or device_id==0:
        print("============== Starting eval ==============")
#        label_txt_path=os.path.join(args.data,'val/label.txt')
#        list_label_names=[]
#        with open(label_txt_path, 'r') as f:
#            for line in f:
#                if line.strip():
#                    list_label_names.append(line.strip())
#        list_label_names=np.array(list_label_names)
        val_dataset = create_imagenet_dataset(args.data,
                                              False,
                                              batch_size=args.batch_size,
                                              img_size=args.img_size)
        model = Model(network,amp_level=args.amp_level)
        
#        predict_labels=[]
        total_count=0
        correct_count=0
        correct_count_top5=0
        start=time.time()
        batch_num=0
        for data in val_dataset:
            batch_num+=1
            batch_start=time.time()
            batch_data=data[0]
            batch_label=data[1]
            batch_results=model.predict(batch_data)
            batch_label=batch_label.asnumpy()
            batch_results=batch_results.asnumpy()
            
            batch_results_1=np.argmax(batch_results,axis=1)
            for i in range(len(batch_results_1)):
                batch_results[i,batch_results_1[i]]=-1000000
                
            batch_results_2=np.argmax(batch_results,axis=1)
            for i in range(len(batch_results_2)):
                batch_results[i,batch_results_2[i]]=-1000000
                
            batch_results_3=np.argmax(batch_results,axis=1)
            for i in range(len(batch_results_3)):
                batch_results[i,batch_results_3[i]]=-1000000
                
            batch_results_4=np.argmax(batch_results,axis=1)
            for i in range(len(batch_results_4)):
                batch_results[i,batch_results_4[i]]=-1000000
                
            batch_results_5=np.argmax(batch_results,axis=1)
            
#            for label in list_label_names[batch_results_1]:
#                predict_labels.append(label)
            total_count+=len(batch_results_1)
            correct_count+=np.sum(batch_results_1==batch_label)
            correct_count_top5+=np.sum(batch_results_1==batch_label)+np.sum(batch_results_2==batch_label)+np.sum(batch_results_3==batch_label)+np.sum(batch_results_4==batch_label)+np.sum(batch_results_5==batch_label)
            batch_end=time.time()
            print(f'====================Batch {batch_num} use time:{(batch_end-batch_start)*1000}ms=============================')
        end=time.time()
        print(f'=============use time {(end-start)*1000}ms================')
            
        print(f'top_1_accuracy:{correct_count/total_count}\n')
        print(f'top_5_accuracy:{correct_count_top5/total_count}')

def get_lr(lr,total_epoches,steps_per_epoch):
    lr_each_step=[]
    for epoch in range(1,total_epoches+1):
        for step in range(1,steps_per_epoch+1):
            decay = math.floor((epoch - 1) / 30)
            new_lr=lr* math.pow(0.1, decay)
            lr_each_step.append(new_lr)
    lr_each_step = np.array(lr_each_step).astype(np.float32)
    return lr_each_step

def print_trainable_params_count(network):
    params=network.trainable_params()
    trainable_params_count=0
    for i in range(len(params)):
        param=params[i]
        shape=param.data.shape
        size=np.prod(shape)
        trainable_params_count+=size
    print("trainable_params_count:"+str(trainable_params_count))

if __name__ == '__main__':
    main()
