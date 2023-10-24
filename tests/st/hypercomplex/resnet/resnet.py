import importlib
from typing import Type, List, Union, Optional
from mindspore import nn, Tensor, ops as P
from resnet.resnet_basic_block import BasicBlock
from resnet.resnet_bottleneck import Bottleneck


class ResNet(nn.Cell):

    def __init__(
            self,
            ops: 'module',
            block: Type[Union[BasicBlock, Bottleneck]],
            layers: List[int],
            num_classes: int,
            in_channels: int = 3,
            zero_init_residual: bool = False,
            group: int = 1,
            width_per_group: int = 64,
            replace_stride_with_dilation: Optional[List[bool]] = None
    ):
        super(ResNet, self).__init__()
        importlib.import_module(ops.__name__)
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        elif len(replace_stride_with_dilation) != 3:
            raise ValueError(
                "replace_stride_with_dilation should be None "
                f"or a 3-element tuple, got {replace_stride_with_dilation}"
            )
        self.group = group
        self.base_width = width_per_group
        self.cbn1 = ops.ConvBn2d(
            in_channels, self.inplanes, kernel_size=3, stride=1, pad_mode='pad', padding=1, has_bias=False
        )
        self.relu = ops.ReLU()
        self.layer1 = self._make_layer(ops, block, 64, layers[0])
        self.layer2 = self._make_layer(
            ops, block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0]
        )
        self.layer3 = self._make_layer(
            ops, block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1]
        )
        self.layer4 = self._make_layer(
            ops, block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2]
        )
        self.avgpool = ops.AvgPool2d(kernel_size=4, stride=4)
        self.fc = nn.Dense(512 if ops.__name__ == 'mindspore.nn' else 1024, num_classes)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    try:
                        if m.cbn3.bn.scale_x is not None:
                            nn.init.constant_(m.cbn3.bn.scale_x, 0)
                        if m.cbn3.bn.scale_y is not None:
                            nn.init.constant_(m.cbn3.bn.scale_y, 0)
                    except AttributeError:
                        pass
                    try:
                        if m.cbn3.bn.scale is not None:
                            nn.init.constant_(m.cbn3.bn.scale, 0)
                    except AttributeError:
                        pass
                elif isinstance(m, BasicBlock):
                    try:
                        if m.cbn2.bn.scale_x is not None:
                            nn.init.constant_(m.cbn2.bn.scale_x, 0)
                        if m.cbn2.bn.scale_y is not None:
                            nn.init.constant_(m.cbn2.bn.scale_y, 0)
                    except AttributeError:
                        pass
                    try:
                        if m.cbn2.bn.scale is not None:
                            nn.init.constant_(m.cbn2.bn.scale, 0)
                    except AttributeError:
                        pass

    def construct(self, x: Tensor) -> Tensor:
        x = self.cbn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        if P.rank(x) == 5:
            x = P.transpose(x, (1, 0, 2, 3, 4))
        x = P.reshape(x, (x.shape[0], -1))
        x = self.fc(x)

        return x

    def _make_layer(
            self,
            ops: 'module',
            block: Type[Union[BasicBlock, Bottleneck]],
            planes: int,
            blocks: int,
            stride: int = 1,
            dilate: bool = False
    ) -> nn.SequentialCell:
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = ops.ConvBn2d(
                self.inplanes,
                planes * block.expansion,
                kernel_size=1,
                stride=stride,
                has_bias=False
            )

        layers = [
            block(
                ops,
                self.inplanes,
                planes,
                stride,
                downsample,
                self.group,
                self.base_width,
                previous_dilation
            )
        ]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    ops,
                    self.inplanes,
                    planes,
                    group=self.group,
                    base_width=self.base_width,
                    dilation=self.dilation
                )
            )

        return nn.SequentialCell(*layers)
