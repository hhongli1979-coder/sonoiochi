"""
# //表示删除
# ///表示修改
# ////表示新增
"""
import mindspore
from mindspore import Parameter, Tensor
import mindspore.nn as nn
import mindspore.ops.operations as P
import copy
import numpy as np


class SuperMobileConvBlock(nn.Cell):

    def __init__(self, in_channels, out_channels, expand_ratio_list, kernel_size_list, stride):

        super(SuperMobileConvBlock, self).__init__()

        hidden_channels_list = [in_channels * expand_ratio for expand_ratio in expand_ratio_list]
        max_hidden_channels = max(hidden_channels_list)
        max_kernel_size = max(kernel_size_list)
        self.l1, self.weight_1 = self.SuperConv2d_gai1(in_channels1=in_channels, out_channels_list1=hidden_channels_list, kernel_size1=1, bias1=False)
        self.l2 = nn.BatchNorm2d(max_hidden_channels)
        self.l3 = nn.ReLU6()
        self.l4, self.weight_4 = self.SuperConv2d_gai1(in_channels1=max_hidden_channels, out_channels1=max_hidden_channels, groups1=max_hidden_channels,
                              kernel_size_list1=kernel_size_list, padding1=(max_kernel_size - 1) // 2, stride1=stride, bias1=False)
        self.l5 = nn.BatchNorm2d(max_hidden_channels)
        self.l6 = nn.ReLU6()
        self.l7 = nn.Conv2d(in_channels=max_hidden_channels, out_channels=out_channels, kernel_size=1, has_bias=False)
        self.l8 = nn.BatchNorm2d(out_channels)

    def SuperConv2d_gai1(self, in_channels1=1, out_channels1=None, out_channels_list1=[], kernel_size1=None, kernel_size_list1=[],
                         padding1=0, stride1=1, dilation1=1, groups1=1, bias1=True):
        max_out_channels = max(out_channels_list1) if out_channels_list1 else out_channels1
        max_kernel_size = max(kernel_size_list1) if kernel_size_list1 else kernel_size1
        channel_masks = []
        prev_out_channels = None
        for out_channels in out_channels_list1:
            # channel_mask = torch.ones(max_out_channels)  # //
            oneslike1 = P.OnesLike()  # ////
            need_ = Tensor(np.array([1] * max_out_channels).astype(np.int32))  # ////
            channel_mask = oneslike1(need_)  # 可能不需要////
            # 最后一个维度上，后面添加（max_out_channels - out_channels）行0元素
            # channel_mask *= nn.functional.pad(torch.ones(out_channels), [0, max_out_channels - out_channels], value=0)  # //
            oneslike2 = P.OnesLike()  # ////
            pad_op1 = P.Pad(((0, 0), (0, max_out_channels - out_channels)))  # ////
            need_ = Tensor(np.random.randn(1, out_channels), mindspore.float32)  # ////
            need_ = pad_op1(oneslike2(need_))  # ////
            squeeze_ = P.Squeeze(0)  # ////
            need_ = squeeze_(need_)  # ////
            channel_mask *= need_  # ////
            if prev_out_channels:
                # channel_mask *= nn.functional.pad(torch.zeros(prev_out_channels), [0, max_out_channels - prev_out_channels], value=1)  # //
                zeroslike1 = P.ZerosLike()  # ////
                pad_op2 = P.Pad(((0, 0), (0, max_out_channels - prev_out_channels)))  # ////
                need_ = Tensor(np.random.randn(1, prev_out_channels), mindspore.float32)  # ////
                need_ = pad_op2(zeroslike1(need_))  # ////
                squeeze_ = P.Squeeze(0)  # ////
                need_ = squeeze_(need_)  # ////
                channel_mask *= need_  # ////
            # channel_mask = channel_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  #//
            expand_dims = P.ExpandDims()  # ////
            channel_mask = expand_dims(channel_mask, -1)  # ////
            channel_mask = expand_dims(channel_mask, -1)  # ////
            channel_mask = expand_dims(channel_mask, -1)  # ////
            prev_out_channels = out_channels
            channel_masks.append(channel_mask)

        # self.register_buffer('channel_masks', torch.stack(channel_masks, dim=0) if out_channels_list else None)  # //
        pack = P.Pack()  # ////
        # self.register_buffer('channel_masks', pack(channel_masks) if out_channels_list else None)  # ////
        channel_masks = Parameter(pack(channel_masks), name="r1", requires_grad=False) if out_channels_list1 else None  # ////
        # self.register_parameter('channel_thresholds', nn.Parameter(torch.zeros(len(out_channels_list))) if out_channels_list else None)  # //
        zeroslike2 = P.ZerosLike()  # ////
        # self.register_parameter('channel_thresholds', Parameter(zeroslike2(len(out_channels_list)), name="w") if out_channels_list else None)  # ////
        need_zeroslike = Tensor(np.array([0] * len(out_channels_list1)), mindspore.float32)
        # need_zeroslike = Tensor(np.random.randn(len(out_channels_list)), mindspore.float32)
        # need_zeroslike = zeroslike2(need_zeroslike)
        channel_thresholds = Parameter(need_zeroslike, name="w", requires_grad=True) if out_channels_list1 else None  # ////

        kernel_masks = []
        prev_kernel_size = None
        for kernel_size in kernel_size_list1:
            # kernel_mask = torch.ones(max_kernel_size, max_kernel_size)  # //
            oneslike3 = P.OnesLike()  # ////
            kernel_mask = oneslike3(Tensor(np.random.randn(max_kernel_size, max_kernel_size).astype(np.float32)))  # ////
            # kernel_mask *= nn.functional.pad(torch.ones(kernel_size, kernel_size), [(max_kernel_size - kernel_size) // 2] * 4, value=0)  # //
            oneslike4 = P.OnesLike()  # ////
            add_new_0 = (max_kernel_size - kernel_size) // 2  # ////
            pad_op3 = P.Pad(((add_new_0, add_new_0), (add_new_0, add_new_0)))  # ////注意，需要验证
            kernel_mask *= pad_op3(oneslike4(Tensor(np.random.randn(kernel_size, kernel_size).astype(np.float32))))  # ////
            if prev_kernel_size:
                # kernel_mask *= nn.functional.pad(torch.zeros(prev_kernel_size, prev_kernel_size), [(max_kernel_size - prev_kernel_size) // 2] * 4, value=1)  # //
                zeroslike3 = P.ZerosLike()  # ////
                add_new_1 = (max_kernel_size - prev_kernel_size) // 2  # ////
                pad_op4 = P.Pad(((add_new_1, add_new_1), (add_new_1, add_new_1)))  # 要改成用1填充，而不是0。注意，需要验证////
                kernel_mask *= pad_op4(zeroslike3(Tensor(np.random.randn(prev_kernel_size, prev_kernel_size).astype(np.float32))))  # ////
            # kernel_mask = kernel_mask.unsqueeze(0).unsqueeze(0)  # //
            expand_dims = P.ExpandDims()  # ////
            kernel_mask = expand_dims(kernel_mask, 0)  # ////
            kernel_mask = expand_dims(kernel_mask, 0)  # ////
            prev_kernel_size = kernel_size
            kernel_masks.append(kernel_mask)

        # self.register_buffer('kernel_masks', torch.stack(kernel_masks, dim=0) if kernel_size_list else None)  # //
        pack = P.Pack()  # ////
        # self.register_buffer('kernel_masks', pack(kernel_masks) if kernel_size_list else None)  # ////
        kernel_masks = Parameter(pack(kernel_masks), name="r2", requires_grad=False) if kernel_size_list1 else None  # ////
        # self.register_parameter('kernel_thresholds', nn.Parameter(torch.zeros(len(kernel_size_list))) if kernel_size_list else None)  # //
        zeroslike4 = P.ZerosLike()  # ////
        # self.register_parameter('kernel_thresholds', Parameter(zeroslike4(len(kernel_size_list)), name="w2") if kernel_size_list else None)  # ////
        need_zeroslike = Tensor(np.array([0] * len(kernel_size_list1)).astype(np.float32))  # ////
        kernel_thresholds = Parameter(need_zeroslike, name="w2", requires_grad=True) if kernel_size_list1 else None  # ////

        # self.register_parameter('weight', nn.Parameter(torch.Tensor(max_out_channels, in_channels // groups, max_kernel_size, max_kernel_size)))  # //
        # self.register_parameter('weight', Parameter(Tensor(max_out_channels, in_channels // groups, max_kernel_size, max_kernel_size), name="w3"))  # ////
        weight = Parameter(Tensor(np.random.randn(max_out_channels, in_channels1 // groups1, max_kernel_size, max_kernel_size), mindspore.float32), name="w3")  # ////
        # self.register_parameter('bias', nn.Parameter(torch.Tensor(max_out_channels)) if bias else None)  # //
        # self.register_parameter('bias', Parameter(Tensor(max_out_channels), name="w4") if bias else None)  # ////
        bias = Parameter(Tensor(np.random.randn(max_out_channels), mindspore.float32), name="w4") if bias1 else None  # ////

        if channel_masks is not None and channel_thresholds is not None:
            weight = weight * self.parametrized_mask(list(channel_masks), list(channel_thresholds), weight)
        if kernel_masks is not None and kernel_thresholds is not None:
            weight = weight * self.parametrized_mask(list(kernel_masks), list(kernel_thresholds), weight)
        # return nn.functional.conv2d(input, weight, self.bias, padding=self.padding, stride=self.stride, dilation=self.dilation, groups=self.groups)  # //
        conv2d_ = P.Conv2D(out_channel=weight.shape[0], kernel_size=weight.shape[2], pad_mode="pad",
                           pad=padding1, stride=stride1, dilation=dilation1)  # 去掉了bias////
        # """
        # # ////
        # """
        # if weight.shape[1] != input1.shape[1]:
        #     need_shape = (weight.shape[0], input1.shape[1], weight.shape[2], weight.shape[3])
        #     broadcast_to = P.BroadcastTo(need_shape)
        #     weight = broadcast_to(weight)
        # return conv2d_(input1, weight)  # ////
        return conv2d_, weight

    def parametrized_mask(self, masks1, thresholds, weight_p):
        if not masks1 or not thresholds:
            return 0
        mask = masks1.pop(0)
        threshold = thresholds.pop(0)
        # norm = torch.norm(self.weight * mask)  # //
        norm_1 = nn.Norm()  # ////
        norm = norm_1(weight_p * mask)  # ////
        # .detach()将variable参数从网络中隔离开，不参与参数更新
        # indicator = (norm > threshold).float() - torch.sigmoid(norm - threshold).detach() + torch.sigmoid(norm - threshold)  # //
        sigmoid_ = P.Sigmoid()  # ////
        indicator = float((norm > threshold).asnumpy()) - sigmoid_(norm - threshold) + sigmoid_(norm - threshold)  # ////
        return indicator * (mask + self.parametrized_mask(masks1, thresholds, weight_p))

    def freeze_weight(self):
        weight = self.weight
        if self.channel_masks is not None and self.channel_thresholds is not None:
            prev_out_channels = None
            for channel_mask, channel_threshold, out_channels in zip(self.channel_masks, self.channel_thresholds, self.out_channels_list):
                if prev_out_channels:
                    # channel_norm = torch.norm(self.weight * channel_mask)  # //
                    norm_2 = nn.Norm()  # ////
                    channel_norm = norm_2(self.weight * channel_mask)  # ////
                    if channel_norm < channel_threshold:
                        weight = weight[..., :prev_out_channels]
                        break
                prev_out_channels = out_channels
        if self.kernel_masks is not None and self.kernel_thresholds is not None:
            prev_kernel_size = None
            for kernel_mask, kernel_threshold, kernel_size in zip(self.kernel_masks, self.kernel_thresholds, self.kernel_size_list):
                if prev_kernel_size:
                    # kernel_norm = torch.norm(self.weight * kernel_mask)  # //
                    norm_3 = nn.Norm()  # ////
                    kernel_norm = norm_3(self.weight * kernel_mask)  # ////
                    if kernel_norm < kernel_threshold:
                        cut = (self.max_kernel_size - prev_kernel_size) // 2
                        weight = weight[..., cut:-cut, cut:-cut]
                        break
                prev_kernel_size = kernel_size

    def construct(self, input):
        if self.weight_1.shape[1] != input.shape[1]:
            need_shape = (self.weight_1.shape[0], input.shape[1], self.weight_1.shape[2], self.weight_1.shape[3])
            broadcast_to = P.BroadcastTo(need_shape)
            weight_1 = broadcast_to(self.weight_1)
            output = self.l1(input, weight_1)
        else:
            output = self.l1(input, self.weight_1)

        output = self.l2(output)
        output = self.l3(output)

        if self.weight_4.shape[1] != output.shape[1]:
            need_shape = (self.weight_4.shape[0], output.shape[1], self.weight_4.shape[2], self.weight_4.shape[3])
            broadcast_to = P.BroadcastTo(need_shape)
            weight_4 = broadcast_to(self.weight_4)
            output = self.l4(output, weight_4)
        else:
            output = self.l4(input, self.weight_4)

        output = self.l5(output)
        output = self.l6(output)
        output = self.l7(output)
        output = self.l8(output)
        if input.shape == output.shape:
            output += input
        return output


class SuperMobileNetV2(nn.Cell):

    def __init__(self, first_conv_param, middle_conv_params, last_conv_param, num_classes, drop_prob=0.2):

        super(SuperMobileNetV2 ,self).__init__()

        """
        # ////
        """
        cell_list_0 = []
        for middle_conv_param in middle_conv_params:
            cell_list_1 = []
            for i in range(middle_conv_param["blocks"]):
                sss = SuperMobileConvBlock(
                        in_channels=middle_conv_param["out_channels"] if i else middle_conv_param["in_channels"],
                        out_channels=middle_conv_param["out_channels"],
                        expand_ratio_list=middle_conv_param["expand_ratio_list"],
                        kernel_size_list=middle_conv_param["kernel_size_list"],
                        stride=1 if i else middle_conv_param["stride"])
                cell_list_1.append(sss)
            cell_list_1 = nn.SequentialCell(cell_list_1)  # ////
            cell_list_0.append(cell_list_1)
        need_sequ_cell = nn.SequentialCell(cell_list_0)

        self.module_ = nn.SequentialCell([
            nn.SequentialCell([  # ///
                nn.Conv2d(
                    in_channels=first_conv_param["in_channels"],  # ///
                    out_channels=first_conv_param["out_channels"],  # ///
                    kernel_size=first_conv_param["kernel_size"],  # ///
                    padding=(first_conv_param["kernel_size"] - 1) // 2,  # ///
                    stride=first_conv_param["stride"],  # ///
                    has_bias=False,  # ///
                    pad_mode="pad"  # ////
                ),
                nn.BatchNorm2d(first_conv_param["out_channels"]),  # ///
                nn.ReLU6()]  # ///
            ),
            # nn.SequentialCell(*[  # ///
                # nn.SequentialCell(*[  # ///
                    # SuperMobileConvBlock(
                        # in_channels=middle_conv_param["out_channels"] if i else middle_conv_param["in_channels"],  # ///
                        # out_channels=middle_conv_param["out_channels"],  # ///
                        # expand_ratio_list=middle_conv_param["expand_ratio_list"],  # ///
                        # kernel_size_list=middle_conv_param["kernel_size_list"],  # ///
                        # stride=1 if i else middle_conv_param["stride"]  # ///
                    # ) for i in range(middle_conv_param["blocks"])  # ///
                # ]) for middle_conv_param in middle_conv_params
            # ]),
            need_sequ_cell,  # ////
            nn.SequentialCell([  # ///
                nn.Conv2d(
                    in_channels=last_conv_param["in_channels"],
                    out_channels=last_conv_param["out_channels"],
                    kernel_size=last_conv_param["kernel_size"],
                    padding=(last_conv_param["kernel_size"] - 1) // 2,
                    stride=last_conv_param["stride"],
                    has_bias=False
                ),
                nn.BatchNorm2d(last_conv_param["out_channels"]),
                nn.ReLU6()]  # ///
            ),
            nn.SequentialCell([  # ///
                # nn.AdaptiveAvgPool2d(1),  # //
                nn.AvgPool2d(kernel_size=7, stride=1),  # kernel_size应该需要改。需要改进////
                nn.Dropout(drop_prob),
                nn.Conv2d(
                    in_channels=last_conv_param["out_channels"],
                    out_channels=num_classes,
                    kernel_size=1,
                    has_bias=True
                )]  # ///
            )
        ])

        # //
        # for module in self.modules():
        #     if isinstance(module, (nn.Conv2d, SuperConv2d_gai)):
        #         nn.init.kaiming_normal_(module.weight, mode='fan_out')
        #         if module.bias is not None:
        #             nn.init.zeros_(module.bias)
        #     elif isinstance(module, nn.BatchNorm2d):
        #         nn.init.ones_(module.weight)
        #         nn.init.zeros_(module.bias)

    def construct(self, input):
        squeeze_1 = P.Squeeze(2)
        final_1 = self.module_(input)
        final_1 = squeeze_1(final_1)
        final_1 = squeeze_1(final_1)
        return final_1

    def train_thresholds(self, val_images, val_labels, threshold_optimizer, criterion, config):

        val_logits = self(val_images)
        val_loss = criterion(val_logits, val_labels) / config.world_size

        threshold_optimizer.zero_grad()

        val_loss.backward()

        # //
        # for threshold in self.thresholds():
        #     distributed.all_reduce(threshold.grad)

        threshold_optimizer.step()

        return val_logits, val_loss

    def train_thresholds_bilevel(self, train_images, train_targets, val_images, val_targets, weight_optimizer, threshold_optimizer, criterion, config):

        # Save current network parameters and optimizer.
        named_weights = copy.deepcopy(list(self.named_weights()))
        named_buffers = copy.deepcopy(list(self.named_buffers()))
        weight_optimizer_state_dict = copy.deepcopy(weight_optimizer.state_dict())

        # Approximate w*(α) by adapting w using only a single training step,
        # without solving the inner optimization completely by training until convergence.
        train_logits = self(train_images)
        train_loss = criterion(train_logits, train_targets) / config.world_size

        weight_optimizer.zero_grad()

        train_loss.backward()

        # //
        # for weight in self.weights():
        #     distributed.all_reduce(weight.grad)

        weight_optimizer.step()

        # Apply chain rule to the approximate architecture gradient.
        # Backward validation loss, but don't update approximate parameter w'.
        val_logits = self(val_images)
        val_loss = criterion(val_logits, val_targets) / config.world_size

        weight_optimizer.zero_grad()
        threshold_optimizer.zero_grad()

        val_loss.backward()

        named_weight_gradients = copy.deepcopy([(name, weight.grad) for name, weight in self.named_weights()])
        # weight_gradient_norm = torch.norm(torch.cat([weight_gradient.reshape(-1) for name, weight_gradient in named_weight_gradients]))  # //
        norm_4 = nn.Norm()  # ////
        op_concat = P.Concat()  # ////
        weight_gradient_norm = norm_4(op_concat([weight_gradient.reshape(-1) for name, weight_gradient in named_weight_gradients]))  # ////

        # Avoid calculate hessian-vector product using the finite difference approximation.
        for weight, (_, prev_weight), (_, prev_weight_gradient) in zip(self.weights(), named_weights, named_weight_gradients):
            weight.data = (prev_weight + prev_weight_gradient * config.epsilon / weight_gradient_norm).data

        train_logits = self(train_images)
        train_loss = criterion(train_logits, train_targets) * -(config.weight_optimizer.lr / (2 * config.epsilon / weight_gradient_norm)) / config.world_size

        train_loss.backward()

        # Avoid calculate hessian-vector product using the finite difference approximation.
        for weight, (_, prev_weight), (_, prev_weight_gradient) in zip(self.weights(), named_weights, named_weight_gradients):
            weight.data = (prev_weight - prev_weight_gradient * config.epsilon / weight_gradient_norm).data

        train_logits = self(train_images)
        train_loss = criterion(train_logits, train_targets) * (config.weight_optimizer.lr / (2 * config.epsilon / weight_gradient_norm)) / config.world_size

        train_loss.backward()

        # //
        # Finally, update architecture parameter.
        # for threshold in self.thresholds():
        #     distributed.all_reduce(threshold.grad)

        threshold_optimizer.step()

        # Restore previous network parameters and optimizer.
        self.load_state_dict(dict(**dict(named_weights), **dict(named_buffers)), strict=True)
        weight_optimizer.load_state_dict(weight_optimizer_state_dict)

        return val_logits, val_loss

    def train_weights(self, train_images, train_targets, weight_optimizer, criterion, config):

        train_logits = self(train_images)
        train_loss = criterion(train_logits, train_targets) / config.world_size

        weight_optimizer.zero_grad()

        train_loss.backward()

        # //
        # for weight in self.weights():
        #     distributed.all_reduce(weight.grad)

        weight_optimizer.step()

        return train_logits, train_loss

    def freeze_weight(self):
        for module in self.modules():
            if isinstance(module, SuperConv2d_gai):
                module.freeze_weight()

    def weights(self):
        for name, parameter in self.named_parameters():
            if 'threshold' not in name:
                yield parameter

    def named_weights(self):
        for name, parameter in self.named_parameters():
            if 'threshold' not in name:
                yield name, parameter

    def weight_gradients(self):
        for name, parameter in self.named_parameters():
            if 'threshold' not in name:
                yield parameter.grad

    def named_weight_gradients(self):
        for name, parameter in self.named_parameters():
            if 'threshold' not in name:
                yield name, parameter.grad

    def thresholds(self):
        for name, parameter in self.named_parameters():
            if 'threshold' in name:
                yield parameter

    def named_thresholds(self):
        for name, parameter in self.named_parameters():
            if 'threshold' in name:
                yield name, parameter

    def threshold_gradients(self):
        for name, parameter in self.named_parameters():
            if 'threshold' in name:
                yield parameter.grad

    def named_threshold_gradients(self):
        for name, parameter in self.named_parameters():
            if 'threshold' in name:
                yield name, parameter.grad
