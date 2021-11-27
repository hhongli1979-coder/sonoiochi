"""Linear Regression Tutorial
The sample can be run on CPU, GPU and Ascend 910 AI processor.
"""
import numpy as np
import ast
import argparse
from mindspore import dataset as ds
from mindspore.common.initializer import Normal
from mindspore import nn, Model, context
from mindspore.train.callback import LossMonitor
from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore.train.callback import SummaryCollector
from mindspore.train.summary import SummaryRecord
from mindspore.train.callback import Callback
from mindspore.communication.management import init, get_rank, get_group_size
class SumRcd(Callback):
   def __init__(self, summary_dir):
       super(SumRcd, self).__init__()
       self._summary_dir = summary_dir
   def __enter__(self):
       self.summary_record = SummaryRecord(self._summary_dir, export_options={"tensor_format": "npy"})
       return self
   def __exit__(self, *e):
       self.summary_record.close()
       return self
   def step_end(self, run_context):
       print("")
       cb_params = run_context.original_args()
       self.summary_record.record(cb_params.cur_step_num)
def get_data(num, w=2.0, b=3.0):
   for _ in range(num):
       x = np.random.uniform(-10.0, 10.0)
       noise = np.random.normal(0, 1)
       y = x * w + b + noise
       yield np.array([x]).astype(np.float32), np.array([y]).astype(np.float32)
def create_dataset(num_data, batch_size=16, repeat_size=1):
   input_data = ds.GeneratorDataset(list(get_data(num_data)), column_names=['data', 'label'])
   input_data = input_data.batch(batch_size)
  # input_data = input_data.repeat(repeat_size)
   return input_data
class LinearNet(nn.Cell):
   def __init__(self):
       super(LinearNet, self).__init__()
       self.fc = nn.Dense(1, 1, Normal(0.02), Normal(0.02))
       self.tensor_summary = P.TensorSummary()
       self.his_summary=P.HistogramSummary()
       self.img_summary=P.ImageSummary()
       self.input_tensor0 = Tensor(np.random.randint(0, 255, [1]))
       self.relu=nn.ReLU()
       self.add = P.TensorAdd()
       self.reduce_sum = P.ReduceSum()
   def construct(self, x):
       self.his_summary("history_tag1",x)
       self.tensor_summary("0d", self.input_tensor0)
       x = self.fc(x)
       y=self.relu(x)
       xsum = self.reduce_sum(x)
       ysum = self.reduce_sum(y)
       print("----------",xsum)
       print("**********",ysum)
       if xsum < ysum:
           y = y+1
           x = self.add(x, y)
       else:
           y = y
           x = self.add(x, y)
       return x
if __name__ == "__main__":
   parser = argparse.ArgumentParser(description='MindSpore tensor export Example')
   parser.add_argument('--device_target', type=str, default="GPU", choices=['Ascend', 'GPU', 'CPU'],
                       help='device where the code will be implemented (default: GPU)')
   parser.add_argument('--summary_dir', type=str, default="./summary_base")
   parser.add_argument('--device_id', type=int, default=7)
   parser.add_argument('--export_options_tensor_format', type=str, default="tensor_format")
   parser.add_argument('--export_options_npy', type=str, default="npy")
   parser.add_argument('--epoch_size', type=int, default=1)
   parser.add_argument('--data_number_step', type=int, default=160)
   parser.add_argument('--dataset_sink_mode', type=ast.literal_eval, default=False,
                       help='dataset_sink_mode is False or True')
   args = parser.parse_args()
   context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
   context.set_context(device_id=1)
   context.set_context(save_graphs=False, save_graphs_path="/home/jimmy/test/xianxing")
   # # context.set_context(save_graphs=True, save_graphs_path="./summary_base_false_sink_graph_mode_dump_mode_1__input_output_0_support_device_7")
   # context.set_context(env_config_path="/opt/nvme1n1/wx971435/xianxing/rdr_config_files/rdr_config.json")
   data_number = 32
   batch_number = 16
   repeat_number = 1
   lr = 0.005
   momentum = 0.9
   net = LinearNet()
   net_loss = nn.loss.MSELoss()
   opt = nn.Momentum(net.trainable_params(), lr, momentum)
   model = Model(net, net_loss, opt)
   ds_train = create_dataset(data_number, batch_size=batch_number, repeat_size=repeat_number)
   print(f"total number of iteration is {data_number/batch_number}")
   # sc = SummaryCollector(summary_dir="./summary_base_tensor_export", collect_freq=1, collect_tensor_freq=1, export_options={"tensor_format": "npy"})
   # sc = SumRcd(summary_dir="./summary_base_tensor_export")
   # model.train(3, ds_train, callbacks=[LossMonitor(), sc], dataset_sink_mode=False)
   model.train(2, ds_train, callbacks=[LossMonitor()], dataset_sink_mode=False)
   for param in net.trainable_params():
       print(param, param.asnumpy())
