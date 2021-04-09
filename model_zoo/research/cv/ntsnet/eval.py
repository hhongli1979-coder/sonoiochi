import argparse
import os
import mindspore
from mindspore import context, set_seed,  Tensor, load_checkpoint, load_param_into_net, ops
from src.config import config
from src.dataset import create_dataset_test
from src.network import NTS_NET
parser = argparse.ArgumentParser(description='ntsnet eval running')
parser.add_argument('--dataset_path', type=str, default=None, help='Dataset path')
parser.add_argument("--checkpoint_path", type=str, required=True, help="Checkpoint file path.")
parser.add_argument("--device_id", type=int, default=0, help="Device id, default is 0.")
args = parser.parse_args()
context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=False)
context.set_context(device_id=config.device_id)
if __name__ == '__main__':
    set_seed(1)
    batch_size = config.batch_size
    test_data_set = create_dataset_test(test_path=os.path.join(args.dataset_path, "test"),
                                          batch_size=batch_size)
    test_data_loader = test_data_set.create_dict_iterator(output_numpy=True)
    ntsnet = NTS_NET(topK=6, num_classes=200)#resnet50path为空的情况下不需要载入
    param_dict = load_checkpoint(args.checkpoint_path)
    load_param_into_net(ntsnet, param_dict)
    ntsnet.set_train(False)
    success_num = 0.0
    total_num = 0.0
    for i, data in enumerate(test_data_loader):
        image_data = Tensor(data['image'], mindspore.float32)
        label = Tensor(data["label"], mindspore.int32)
        _, scrutinizer_out, _, _ = ntsnet(image_data)
        result_label, _ = ops.ArgMaxWithValue(1)(scrutinizer_out)
        success_num = success_num + sum((result_label == label).asnumpy())
        total_num = total_num + float(image_data.shape[0])
    print("ckpt file name: ",args.checkpoint_path)
    print("accuracy: ",round(success_num/total_num,3))