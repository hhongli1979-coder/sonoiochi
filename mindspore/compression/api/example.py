from mindspore import Model, nn
from model_compression import ModelCompression
from model_opt import ModelOpt
from policy import Policy, PolicyType

class Net(nn.Cell):
    def __init__(self, num_class=10, num_channel=1):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.fc1 = nn.Dense(16*5*5, 120, weight_init='ones')
        self.fc2 = nn.Dense(120, 84, weight_init='ones')
        self.fc3 = nn.Dense(84, num_class, weight_init='ones')
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()

    def construct(self, x):
        x = self.max_pool2d(self.relu(self.conv1(x)))
        x = self.max_pool2d(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class QuantizePolicy(Policy):
    def __init__(self):
        self._type = PolicyType.kQuantization
        self._id = 1

    def model_transform(self, model, config):
        quant_type = config.quant_type # weight quant
        quant_stategy = config.quant_stategy # which layer use what quant stategy
        # wrapper and replace layer


# 定义并注册自己的QuantWrapperCell
# 根据模型编写config
net = Net()
loss = nn.SoftmaxCrossEntropyWithLogits()
optim = nn.Momentum(params=net.trainable_params(), learning_rate=0.1, momentum=0.9)
model_compression = ModelCompression(net, loss_fn=loss, optimizer=optim, metrics=None)
model_compression.add_policy(QuantizePolicy())
config = None
dataset = None
model = model_compression.optimize(config=config, network=net, loss_fn=loss, optimizer=optim, metrics=None)
model.train(2, dataset)
