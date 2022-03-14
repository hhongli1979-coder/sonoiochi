import os
import mindspore
from mindspore import Tensor
import mindspore.ops as ops
from mindspore.common import dtype as mstype
import mindspore.dataset as de
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.vision.c_transforms as vision
import numpy as np

def get_device_id():
    device_id = os.getenv('DEVICE_ID', '0')
    return int(device_id)

def get_device_num():
    device_num = os.getenv('RANK_SIZE', '1')
    return int(device_num)

def get_rank_id():
    global_rank_id = os.getenv('RANK_ID', '0')
    return int(global_rank_id)

def nll(outputs, labels):
    print(outputs)
    outputs = Tensor(outputs, mstype.float32).asnumpy()
    labels = labels.asnumpy().astype(int)
    idx = (np.arange(labels.size), labels)
    ps = outputs[idx]
    nll = -np.sum(np.log(ps)) / ps.size
    return nll

def vgg_create_dataset(data_home, batch_size, sample_num = 200):
    data_dir = os.path.join(data_home, "cifar-10-batches-bin")
    sampler = de.SequentialSampler(start_index=0, num_samples=sample_num*batch_size)
    data_set = de.Cifar10Dataset(data_dir, sampler=sampler)

    changeswap_op = vision.HWC2CHW()
    image_cast_op = C.TypeCast(mstype.float32)
    type_cast_op = C.TypeCast(mstype.int32)

    data_set = data_set.map(operations=type_cast_op, input_columns="label")
    data_set = data_set.map(operations=[changeswap_op, image_cast_op], input_columns="image")
    data_set = data_set.batch(batch_size=batch_size, drop_remainder=True)

    return data_set

def train(model, iterator, verbose, log_path):
    loss_sum = 0.0
    correct_sum = 0.0
    ops_argmax = mindspore.ops.Argmax(axis=1)
    ops_equal_count = mindspore.ops.EqualCount()

    steps = sum(1 for _ in iterator)

    for i, (input, target) in enumerate(iterator):
        output = model.network.backbone_network(input)
        loss = model(input, target)

        loss_sum += loss
        pred = ops_argmax(output)
        correct = ops_equal_count(pred, target).item(0) / float(target.shape[0])
        correct_sum += correct

        if verbose:
            print("train step: {}/{}, loss:{}, acc:{}".format(i+1, steps, loss, correct))
            with open(log_path, 'a') as f:
                print("train step: {}/{}, loss:{}, acc:{}".format(i+1, steps, loss, correct), file=f)

    return (loss_sum / (i+1), correct_sum / (i+1))

def eval(model, iterator, verbose, log_path):
    loss_sum = 0.0
    correct_sum = 0.0
    ops_argmax = mindspore.ops.Argmax(axis=1)
    ops_equal_count = mindspore.ops.EqualCount()

    steps = sum(1 for _ in iterator)

    for i, (input, target) in enumerate(iterator):
        output = model.backbone_network(input)
        loss = model(input, target)

        loss_sum += loss
        pred = ops_argmax(output)
        correct = ops_equal_count(pred, target).item(0) / float(target.shape[0])
        correct_sum += correct
        if verbose:
            print("valid step: {}/{}, loss:{}, acc:{}".format(i+1, steps, loss, correct))
            with open(log_path, 'a') as f:
                print("valid step: {}/{}, loss:{}, acc:{}".format(i+1, steps, loss, correct), file=f)

    return (loss_sum / (i+1), correct_sum / (i+1))

def eval_swag(model, criterion, iterator, train_iterator, n, verbose, log_path, batch_size, num_classes):
    loss_sum = 0.0
    correct_sum = 0.0
    ops_argmax = mindspore.ops.Argmax(axis=1)
    ops_equal_count = mindspore.ops.EqualCount()
    ops_softmax = ops.Softmax()

    steps = sum(1 for _ in iterator)

    output = Tensor(np.zeros((steps, batch_size, num_classes)), mstype.float32)
    label = Tensor(np.zeros((steps, batch_size)), mstype.int32)

    model.sample_prepare()
    for _ in range(n):
        model.sample_one()
        model.bn_update(train_iterator)
        for i, (input, target) in enumerate(iterator):
            output[i] += ops_softmax(model(input))
            label[i] = target
    for i in range(steps):
        loss = criterion(output[i] / n, label[i])
        loss_sum += loss
        pred = ops_argmax(output[i])
        correct = ops_equal_count(pred, label[i]).item(0) / float(batch_size)
        correct_sum += correct
        if verbose:
            print("valid step: {}/{}, loss:{}, acc:{}".format(i+1, steps, loss, correct))
            with open(log_path, 'a') as f:
                print("valid step: {}/{}, loss:{}, acc:{}".format(i+1, steps, loss, correct), file=f)

    return (loss_sum / (i+1), correct_sum / (i+1))

def save_checkpoint(net, dir, epoch, name="checkpoint"):
    filepath = os.path.join(dir, "%s-%d.pt" % (name, epoch))
    mindspore.save_checkpoint(net, filepath)