import os
from io import BytesIO
import numpy as np
import mindspore.nn as nn
from mindspore import context, Model, Tensor, export, load

class LeNet5(nn.Cell):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv = nn.Conv2d(3, 64, 3, has_bias=False, weight_init='normal', pad_mode='valid')
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Dense(64 * 222 * 222, 3)

    def construct(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.flatten(x)
        out = self.fc(x)
        return out

def encrypt_func(model_stream, key):
    plain_data = BytesIO()
    plain_data.write(model_stream)
    return plain_data.getvalue()

def decrypt_func(cipher_file, key):
    with open(cipher_file, 'rb') as f:
        plain_data = f.read()
    f.close()
    return plain_data

def test_load_lenet_with_encryption():
    """
    Feature: Load encrypted LeNet to MindIR
    Description: Test load API to load network with encryption into MindIR
    Expectation: load successfully, and the result stays the same after encrypt/decrypt
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    network = LeNet5()
    file_name = "lenet_preprocess"
    input_tensor = Tensor(np.random.randint(0, 255, [1, 3, 224, 224]).astype(np.float32))

    export(network, input_tensor, file_name=file_name, file_format='MINDIR',
           enc_key=b'123456789', enc_mode=encrypt_func)
    verify_name = file_name + ".mindir"
    assert os.path.exists(verify_name)
    graph = load(verify_name, dec_key=b'123456789', dec_mode=decrypt_func)
    dec_net = nn.GraphCell(graph)
    origin_model = Model(network)
    dec_model = Model(dec_net)
    assert np.all(origin_model.predict(input_tensor).asnumpy() == dec_model.predict(input_tensor).asnumpy())
    os.remove(verify_name)
