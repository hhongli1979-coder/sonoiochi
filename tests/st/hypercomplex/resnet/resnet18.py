from resnet.resnet import ResNet
from resnet.resnet_basic_block import BasicBlock


class ResNet18(ResNet):

    def __init__(self, ops: 'module', num_classes: int, in_channels: int):
        super(ResNet18, self).__init__(
            ops, BasicBlock, [2, 2, 2, 2], num_classes, in_channels
        )
