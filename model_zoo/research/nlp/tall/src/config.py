'''
CONFIG
'''
import os
from mindspore import context
from datetime import datetime


class CONFIG:
    ''' CONFIG，配置训练相关参数 '''
    def __init__(self, data_dir, log_dir=None):
        super(CONFIG, self).__init__()
        # 随机种子
        self.seed = 2021

        # 硬件设备选择
        self.mode = context.GRAPH_MODE
        self.device_target = 'Ascend'
        self.device_id = 0

        # 数据集路径
        # self.data_path = os.getenv('DATA_PATH')
        self.data_path = data_dir
        self.valid_csv_path = os.path.join(self.data_path, "exp_data/TACoS/val_clip-sentvec.pkl")
        self.test_csv_path = os.path.join(self.data_path, "exp_data/TACoS/test_clip-sentvec.pkl")
        self.train_csv_path = os.path.join(self.data_path, "exp_data/TACoS/train_clip-sentvec.pkl")
        self.test_feature_dir = os.path.join(self.data_path, "Interval128_256_overlap0.8_c3d_fc6/")
        self.train_feature_dir = os.path.join(self.data_path, "Interval64_128_256_512_overlap0.8_c3d_fc6/")
        self.movie_length_info_path = "./video_allframes_info_unix.pkl"

        # 数据加载
        self.buffer_size = 1024
        self.context_num = 1
        self.context_size = 128  # 没有真正使用
        self.IoU = 0.5
        self.nIoU = 0.15

        # 训练策略
        self.max_epoch = 20
        self.batch_size = 8
        self.test_batch_size = 256

        # 优化器超参数
        self.optimizer = 'Momentum'
        self.lr = 2e-5
        self.weight_decay = 1e-5
        self.momentum = 0.9

        # 模型超参数
        self.visual_dim = 4096 * 3
        self.sentence_embed_dim = 4800
        self.semantic_dim = 1024  # the size of visual and semantic comparison size
        self.middle_layer_dim = 1024
        self.lambda_reg = 0.01
        self.alpha = 1.0 / self.batch_size

        # 训练日志
        self.save_log = True
        now_time = datetime.now()
        time_str = datetime.strftime(now_time, '%m-%d_%H-%M')
        if log_dir == None:
            self.log_dir = os.path.join("logs", time_str)
        else:
            self.log_dir = log_dir
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        self.log_txt_path = os.path.join(self.log_dir, "log.txt")
        self.test_output_path = os.path.join(self.log_dir, "ctrl_test_results.txt")


    def __str__(self):
        return f"log_dir:{str(self.log_dir)}\noptimizer:{str(self.optimizer)}" \
               f"\nvs_lr:{str(self.vs_lr)}\nbatch_size:{str(self.batch_size)}" \
               f"\nmax_epoch:{str(self.max_epoch)}\nsemantic_dim:{str(self.semantic_dim)}" \
               f"\nmiddle_layer_dim:{str(self.middle_layer_dim)}"
