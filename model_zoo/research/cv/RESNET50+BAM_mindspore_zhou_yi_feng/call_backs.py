from mindspore.train.callback._callback import Callback
import time
import os
import numpy as np
from mindspore.train.serialization import save_checkpoint,export
from dataset import get_device_info
from mindspore import Tensor
from mindspore import context

device_id,device_num=get_device_info()

class Val_Callback(Callback):
    def __init__(self,model,train_dataset,val_dataset,checkpoint_path,prefix,network,img_size,is_eval_train_dataset='False'):
        super(Val_Callback, self).__init__()
        self.model=model
        self.train_dataset=train_dataset
        self.val_dataset=val_dataset
        self.checkpoint_path=checkpoint_path
        self.max_val_acc=0
        self.prefix=prefix
        self.network=network
        self.img_size=img_size
        self.is_eval_train_dataset=is_eval_train_dataset
    
    def epoch_end(self, run_context):
        if self.is_eval_train_dataset=='True':
            start=time.time()
            train_result = self.model.eval(self.train_dataset, dataset_sink_mode=False)
            end=time.time()
            print("==========train metrics:"+str(train_result)+" use times:"+str((end-start)*1000)+"ms=========================")
        start=time.time()
        val_result = self.model.eval(self.val_dataset, dataset_sink_mode=False)
        end=time.time()
        print("==========val metrics:"+str(val_result)+" use times:"+str((end-start)*1000)+"ms=========================")
        val_acc=val_result['top_1_accuracy']
        if val_acc>self.max_val_acc:
            print('=================save checkpoint....====================')
            self.max_val_acc=val_acc
            cb_params = run_context.original_args()
            epoch=cb_params.cur_epoch_num
            model_info=self.prefix+'_valacc'+str(val_acc)+'_epoch'+str(epoch)
            if self.checkpoint_path.startswith('s3://') or self.checkpoint_path.startswith('obs://'):
                save_path='/cache/save_model/'
            else:
                save_path=self.checkpoint_path
            save_path=os.path.join(save_path,model_info)
            #保存checkpoint文件
            ckpt_path=os.path.join(save_path,'checkpoint')
            if not os.path.exists(ckpt_path):
                os.makedirs(ckpt_path)
            ckpt_file=os.path.join(ckpt_path,'model_checkpoint.ckpt')
            save_checkpoint(cb_params.train_network,ckpt_file)
#            #定义模型输入shape
#            input = np.random.uniform(0.0, 1.0, size=[1, 3, self.img_size, self.img_size]).astype(np.float32)
#            #导出ONNX格式的模型
#            onnx_path=os.path.join(save_path,'onnx')
#            if not os.path.exists(onnx_path):
#                os.makedirs(onnx_path)
#            onnx_file=os.path.join(onnx_path,'model.onnx')
#            export(self.network, Tensor(input), file_name=onnx_file, file_format='ONNX')
#            #导出AIR格式文件,AIR格式只有在Ascend环境下才能导出
#            if context.get_context('device_target')=='Ascend':
#                air_path=os.path.join(save_path,'air')
#                if not os.path.exists(air_path):
#                    os.makedirs(air_path)
#                air_file=os.path.join(air_path,'model.air')
#                export(self.network, Tensor(input), file_name=air_file, file_format='AIR')
#            #导出MINDIR格式文件
#            mindir_path=os.path.join(save_path,'mindir')
#            if not os.path.exists(mindir_path):
#                os.makedirs(mindir_path)
#            mindir_file=os.path.join(mindir_path,'model.mindir')
#            export(self.network, Tensor(input), file_name=mindir_file, file_format='MINDIR')
            print('==============save checkpoint finished===================')
        print(f'The best accuracy is {self.max_val_acc}')

class PerformanceCallback(Callback):
    """
    Training performance callback.

    Args:
        batch_size (int): Batch number for one step.
    """

    def __init__(self, batch_size,step_size):
        super(PerformanceCallback, self).__init__()
        self.batch_size = batch_size
        self.step_size=step_size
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

        if params.cur_step_num % 200 == 0 and device_id == 0:
            print(f'epoch {params.cur_epoch_num} cost time = {cost_time}, train step num: {train_steps}, '
                  f'one step time: {1000*cost_time/train_steps} ms, avg: {1000*self.avg/train_steps} ms '
                  f'train samples per second of cluster: {device_num*train_steps*self.batch_size/self.avg:.1f}\n')
        self.last_step = run_context.original_args().cur_step_num