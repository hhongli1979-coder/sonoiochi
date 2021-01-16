
__all__ = ['ModelConfig', 'TrainConfig']

class ModelConfig(object):
    def __init__(self, vocab_size, batch_size, seq_length, embed_table='normal'):
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.num_classes = 5
        self.wordvec_length = 300
        self.rnn_hidden_size = 300
        self.text_hidden_size = 400
        self.drop_out = 0.5
        self.embed_table = embed_table
        self.num_layers = 1

class TrainConfig(object):
    def __init__(self):
        self.batch_size = 64
        self.seq_length = 55
        self.epoch_size = 3
        self.lr_normal = 1.2e-3
        self.weight_decay = 0
        self.warmup_range = 0 / 20
        self.normalrun_range = 13 / 20
        self.shrink1_range = 0 / 20
        self.shrink2_range = 7 / 20
        self.keep_checkpoint_max = 4
        self.data_path = "./data/SST/"
        self.glove_path = "./data/glove.42B/glove.42B.300d.txt"
        self.device_target = 'GPU'