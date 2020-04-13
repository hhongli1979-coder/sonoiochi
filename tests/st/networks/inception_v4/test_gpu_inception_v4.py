# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import argparse
import numpy as np
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.nn.metrics import EvaluationBase
from mindspore.train import Model, ParallelMode
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor
import mindspore.context as context
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from inception_v4 import InceptionV4
from mindspore.communication.management import init, NCCL_WORLD_COMM_GROUP, get_rank, get_group_size

import mindspore.dataset as de
import mindspore.dataset.transforms.c_transforms as Ct
import mindspore.dataset.transforms.vision.c_transforms as C
from mindspore.common import dtype as mstype


def create_training_dataset(batch_size=32, repeat_num=1, thread_conf=8,
                            rank_num=8, rank_id=get_rank(), data_dir="./imagenet/train"):
  ds = de.ImageFolderDatasetV2(data_dir, num_parallel_workers=thread_conf, num_shards=rank_num, shard_id=rank_id, shuffle=True)
  
  resize_height = 299
  rescale = 1.0 / 255.0
  shift = 0.0
  rank_id = 10
  
  type_cast_op = Ct.TypeCast(mstype.int32)
  decode_op = C.Decode()
  random_resize_crop_op = C.RandomCropDecodeResize(resize_height, (0.08, 1.0), (0.75, 1.33), max_attempts=100)
  h_flip_op = C.RandomHorizontalFlip(rank_id / (rank_id + 1))
  rescale_op = C.Rescale(rescale, shift)
  normalize_op = C.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
  changeswap_op = C.HWC2CHW()

  ctrans = [decode_op,
            random_resize_crop_op,
            h_flip_op,
            rescale_op,
            normalize_op,
            changeswap_op]

  ds = ds.map(input_columns='label', operations=type_cast_op, num_parallel_workers=4)
  ds = ds.map(input_columns='image', operations=ctrans, num_parallel_workers=4)
  ds = ds.batch(batch_size, drop_remainder=True)
  ds = ds.repeate(repeat_num)
  return ds


def create_validate_dataset(batch_size=32, data_dir='./imagenet/val'):
  ds = de.ImageFolderDatasetV2(data_dir, num_parallel_workers=4)
  
  resize_height = 299
  resize_width = 299
  rescale = 1.0 / 255.0
  shift = 0.0
  
  type_cast_op = Ct.TypeCast(mstype.int32)
  decode_op = C.Decode()
  resize_op = C.Resize((resize_height, resize_width))
  rescale_op = C.Rescale(rescale, shift)
  normalize_op = C.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
  changeswap_op = C.HWC2CHW()

  ctrans = [decode_op,
            resize_op,
            rescale_op,
            normalize_op,
            changeswap_op]

  ds = ds.map(input_columns='label', operations=type_cast_op, num_parallel_workers=4)
  ds = ds.map(input_columns='image', operations=ctrans, num_parallel_workers=4)
  ds = ds.batch(batch_size, drop_remainder=True)
  return ds


class CustomLoss(nn.Cell):
  def __init__(self, is_grad=True, factor1=1.0, factor2=0.4):
    super(CustomLoss, self).__init__()
    self.factor1 = factor1
    self.factor2 = factor2
    self.sparse_softmax_cross_entropy = P.SparseSoftmaxCrossEntropyWithLogits(is_grad=is_grad)

  def construct(self, logits, labels):
    primary, aux = logits
    loss1 = self.sparse_softmax_cross_entropy(primary, labels)
    loss2 = self.sparse_softmax_cross_entropy(aux, labels)
    return self.factor1 * loss1 + self.factor2 * loss2

class CustomAccuracy(EvaluationBase):
    def __init__(self, eval_type='classification'):
        super(CustomAccuracy, self).__init__(eval_type)
        self.clear()

    def clear(self):
        """Clears the internal evaluation result."""
        self._correct_num = 0
        self._total_num = 0
        self._class_num = 0

    def update(self, *inputs):
        if len(inputs) != 2:
            raise ValueError('Accuracy need 2 inputs (y_pred, y), but got {}'.format(len(inputs)))
        y_pred = inputs[0][0].asnumpy()
        y = self._convert_data(inputs[1])
        if self._type == 'classification' and y_pred.ndim == y.ndim and self._check_onehot_data(y):
            y = y.argmax(axis=1)
        self._check_shape(y_pred, y)
        self._check_value(y_pred, y)

        if self._class_num == 0:
            self._class_num = y_pred.shape[1]
        elif y_pred.shape[1] != self._class_num:
            raise ValueError('Class number not match, last input data contain {} classes, but current data contain {} '
                             'classes'.format(self._class_num, y_pred.shape[1]))

        if self._type == 'classification':
            indices = y_pred.argmax(axis=1)
            result = (np.equal(indices, y) * 1).reshape(-1)
        elif self._type == 'multilabel':
            dimension_index = y_pred.ndim - 1
            y_pred = y_pred.swapaxes(1, dimension_index).reshape(-1, self._class_num)
            y = y.swapaxes(1, dimension_index).reshape(-1, self._class_num)
            result = np.equal(y_pred, y).all(axis=1) * 1

        self._correct_num += result.sum()
        self._total_num += result.shape[0]

    def eval(self):
        if self._total_num == 0:
            raise RuntimeError('Accuary can not be calculated, because the number of samples is 0.')
        return self._correct_num / self._total_num

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='Mindspore Inception V4')
  parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'],
                      help='implement phase, set to train or test')
  parser.add_argument('--data_path', type=str, default='./data', help='path where the dataset store')
  parser.add_argument('--ckpt_path', type=str, default='./ckpt',
                      help='if mode is test, must provide path where the trained ckpt file')
  parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
  parser.add_argument('--decay', type=float, default=0.9, help='decay')
  parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
  parser.add_argument('--batch_size', type=int, default=32, help='batch size')
  parser.add_argument('--epoch_num', type=int, default=100, help='epoch num')
  args = parser.parse_args()

  context.set_context(mode=context.GRAPH_MODE, save_graphs=False, device_target='GPU')
  init('nccl')
  print('rank_id: ' + str(get_rank()) + ', rank_size: ' + str(get_group_size()))
  context.set_auto_parallel_context(ParallelMode=ParallelMode.DATA_PARALLEL, mirro_mean=True, device_num=get_group_size())

  network = InceptionV4(num_classes=1001)
  opt = nn.RMSProp(network.trainable_params(), args.lr, args.decay, args.momentum)
  loss = CustomLoss(is_grad=False, factor1=1.0, factor2=0.4)
  model = Model(network, loss, opt, {'acc', CustomLoss()})

  if args.mode == 'train':
    print('======================== Starting training ==========================')
    ds_train = create_training_dataset(args.batch_size, args.epoch_num, args.data_path)
    config_ck = CheckpointConfig(save_checkpoint_steps=1562, keep_checkpoint_max=10)
    ckpt_dir = args.ckpt_path + str(get_rank()) + '/'
    ckpt_cb = ModelCheckpoint(prefix='checkpoint_inceptionv4', directory=ckpt_dir, config=config_ck)
    model.train(args.epoch_num, ds_train, callbacks=[ckpt_cb, LossMonitor()])
  elif args.mode == 'test':
    print('======================== Starting Testing ==========================')
    param_dict = load_checkpoint(args.ckpt_path)
    load_param_into_net(network, param_dict)
    ds_eval = create_validate_dataset()
    acc = model.eval(ds_eval)
    print('======================== Accuracy:{} =========================='.format(acc))
