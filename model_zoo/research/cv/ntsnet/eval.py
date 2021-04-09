import argparse
import os

import mindspore
from mindspore import context, set_seed,  Tensor, load_checkpoint, load_param_into_net, ops
from mindspore.communication import init
from mindspore.context import ParallelMode
from src.config import config

import moxing as mox

from src.dataset import create_dataset_test
from src.network import NTS_NET


device_id = int(os.getenv('DEVICE_ID'))
device_num = int(os.getenv('RANK_SIZE'))
batch_size = config.batch_size



local_input_url = '/cache/data' + str(device_id)
local_output_url = '/cache/ckpt' + str(device_id)
resnet50Path = os.path.join(local_input_url,"resnet50_top.ckpt")
parser = argparse.ArgumentParser(description='ntsnet cloud running')
parser.add_argument('--device_target', type=str, default='Ascend', choices=('Ascend', 'GPU'),
                        help='device where the code will be implemented (default: Ascend)')
# parser.add_argument('--device_id', type=int, default=0, help='device id of GPU or Ascend. (Default: 0)')
parser.add_argument('--data_url', required=True, default=None, help='Location of data.')
parser.add_argument('--train_url', required=True, default=None, help='Location of training outputs.')


args = parser.parse_args()


context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target, save_graphs=False)  # 3.8修改 mode改为graph
context.set_context(device_id=device_id)


if device_num > 1:
        init()
        context.set_auto_parallel_context(device_num=device_num,
                                          global_rank=device_id,  # 3.8修改 添加global_rank
                                          parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True)

# download dataset from obs to cache
mox.file.copy_parallel(src_url=args.data_url, dst_url=local_input_url)
for i in range(1, 201):
    ckptstr = "ntsnet-" + str(i) + "_750.ckpt"
    mox.file.copy_parallel(src_url=os.path.join(args.train_url, ckptstr),
                           dst_url=os.path.join(local_output_url, ckptstr))


def myprint1(obj):
    if device_num == 1 or device_id == 0:
        with open(os.path.join(local_output_url, 'eval.log'), 'a') as f:
            f.write(str(obj))
            f.write(' \r\n')


def myprint2(obj1, obj2):
    if device_num == 1 or device_id == 0:
        with open(os.path.join(local_output_url, 'eval.log'), 'a') as f:
            f.write(str(obj1))
            f.write(' ')
            f.write(str(obj2))
            f.write(' \r\n')
mox.file.copy_parallel(src_url=os.path.join(args.train_url,"eval.log"), dst_url=os.path.join(local_output_url,"eval.log"))
if __name__ == '__main__':
    set_seed(1)
    test_data_set = create_dataset_test(test_path=os.path.join(local_input_url, "CUB_200_2011/test"),
                                          batch_size=batch_size)
    test_data_loader = test_data_set.create_dict_iterator(output_numpy=True)

    for i in range(1, 201):
        ckptstr = "ntsnet-" + str(i) + "_750.ckpt"
        ntsnet = NTS_NET(topK=6, num_classes=200,resnet50Path=resnet50Path)
        param_dict = load_checkpoint(os.path.join(local_output_url,ckptstr))
        ss = load_param_into_net(ntsnet, param_dict)
        ntsnet.set_train(False)

        success_num = 0.0
        total_num = 0.0
        for i, data in enumerate(test_data_loader):

            image_data = Tensor(data['image'], mindspore.float32)
            label = Tensor(data["label"], mindspore.int32)  # (batch_size,)
            _, scrutinizer_out, _, _ = ntsnet(image_data)
            # scrutinizer_out(batch_size, 200)
            result_label, _ = ops.ArgMaxWithValue(1)(scrutinizer_out)

            success_num = success_num + sum((result_label == label).asnumpy())
            total_num = total_num + float(image_data.shape[0])





        myprint2("ckpt file name: ",ckptstr)
        myprint2("accuracy: ",round(success_num/total_num,3))



        mox.file.copy_parallel(src_url=os.path.join(local_output_url, "eval.log"), dst_url=os.path.join(args.train_url, "eval.log"))
