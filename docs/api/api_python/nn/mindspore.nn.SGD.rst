mindspore.nn.SGD
================

.. py:class:: mindspore.nn.SGD(params, learning_rate=0.1, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False, loss_scale=1.0)

    随机梯度下降的实现。动量可选。

    SGD相关介绍参见 `SGD <https://en.wikipedia.org/wiki/Stochastic_gradient_dencent>`_ 。

    Nesterov动量公式参见论文 `On the importance of initialization and momentum in deep learning <http://proceedings.mlr.press/v28/sutskever13.html>`_ 。
    伪代码如下：

    ..math::
        \begin{aligned}
            \hline
            &\text{\textbf{Input:}}\ \eta\text{（学习率）,}\ w_0\text{（参数初值）,}\ f(w)\text{（目标函数）,} \ \lambda\text{（权值衰减）,}\\
            &\qquad\quad\ \mu\ \text{（动量因数）, \texttt{use\_nesterov}} \\
            &\text{\textbf{Output:}}\ w_t\text{（输出参数）} \\
            \hline
            &v_0 = 0 \\
            &\text{For}\ t\leftarrow 1\ \text{to}\ \dots \\
            &\qquad \text{If \texttt{use\_nesterov} then}\ v_{t} \leftarrow \mu v_{t-1} - \eta \nabla_w f(w_{t-1} - \mu\eta v_{t-1}) \\
            &\qquad \text{else}\ v_{t} \leftarrow \mu v_{t-1} - \eta \nabla_w f(w_{t-1}) \\
            &\qquad w_{t} \leftarrow (1-\eta\lambda) w_{t-1} + v_{t} \\
            &\qquad \text{If converges then break} \\
            \hline
        \end{aligned}

    .. note::

        .. include:: mindspore.nn.optim_note_weight_decay.rst

    参数：
        - **params** (Union[list[Parameter], list[dict]]) - 当 `params` 为会更新的 `Parameter` 列表时，`params` 中的元素必须为类 `Parameter`。当 `params` 为 `dict` 列表时，"params"、"lr"、"weight_decay"、"grad_centralization"和"order_params"为可以解析的键。

          .. include:: mindspore.nn.optim_group_param.rst
          .. include:: mindspore.nn.optim_group_lr.rst

          - **weight_decay** : 目前不支持通过参数分组使用不同的weight_decay。

          .. include:: mindspore.nn.optim_group_gc.rst
          .. include:: mindspore.nn.optim_group_order.rst

        - **learning_rate** (Union[float, int, Tensor, Iterable, LearningRateSchedule]) - 默认值：0.1。

          .. include:: mindspore.nn.optim_arg_dynamic_lr.rst

        - **momentum** (float) - 浮点动量，必须大于等于0.0。默认值：0.0。
        - **dampening** (float) - 浮点动量阻尼值，必须大于等于0.0。默认值：0.0。
        - **weight_decay** (float) - 权重衰减（L2 penalty），必须大于等于0。默认值：0.0。
        - **nesterov** (bool) - 启用Nesterov动量。如果使用Nesterov，动量必须为正，阻尼必须等于0.0。默认值：False。

        .. include:: mindspore.nn.optim_arg_loss_scale.rst

    输入：
        - **gradients** (tuple[Tensor]) - `params` 的梯度，shape与 `params` 相同。

    输出：
        Tensor[bool]，值为True。

    异常：
        - **ValueError** - 动量、阻尼或重量衰减值小于0.0。
