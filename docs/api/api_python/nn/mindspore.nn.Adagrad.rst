mindspore.nn.Adagrad
=====================

.. py:class:: mindspore.nn.Adagrad(*args, **kwargs)

    Adagrad算法的实现。

    Adagrad用于在线学习和随机优化。
    请参阅论文 `Efficient Learning using Forward-Backward Splitting <https://proceedings.neurips.cc/paper/2009/file/621bf66ddb7c962aa0d22ac97d69b793-Paper.pdf>`_。
    伪代码如下：

    ..math::
        \begin{aligned}
            \hline
            &\text{\textbf{Input:}}\ \eta\text{（学习率）,}\ w_0\text{（参数初值）,}\ f(w)\text{（目标函数）,} \\
            &\qquad\quad\ \lambda\text{（权重衰减）,}\ h_0\text{（初始$h$值）} \\
            &\text{\textbf{Output:}}\ w_t\text{（输出参数）} \\
            \hline
            &\text{For}\ t\leftarrow 1\ \text{to}\ \dots \\
            &\qquad g\leftarrow\nabla_w f(w_{t-1}) \\
            &\qquad \text{If}\ \lambda\neq 0\ \text{then}\ g\leftarrow g+\lambda w_{t-1} \\
            &\qquad h_{t} \leftarrow h_{t-1} + g\odot g \\
            &\qquad w_{t} \leftarrow w_{t_1} - \dfrac{\eta g}{\sqrt{h_{t}}} \\
            &\qquad \text{If converges then break} \\
            \hline
        \end{aligned}

    .. note::
        .. include:: mindspore.nn.optim_note_weight_decay.rst

    **参数：**

    - **params** (Union[list[Parameter], list[dict]]) - 必须是 `Parameter` 组成的列表或字典组成的列表。当列表元素是字典时，字典的键可以是"params"、"lr"、"weight_decay"、"grad_centralization"和"order_params"：

      .. include:: mindspore.nn.optim_group_param.rst
      .. include:: mindspore.nn.optim_group_lr.rst
      .. include:: mindspore.nn.optim_group_weight_decay.rst
      .. include:: mindspore.nn.optim_group_gc.rst
      .. include:: mindspore.nn.optim_group_order.rst

    - **accum** (float) - 累加器 :math:`h` 的初始值，必须大于等于零。默认值：0.1。
    - **learning_rate** (Union[float, Tensor, Iterable, LearningRateSchedule]) - 默认值：0.001。

      .. include:: mindspore.nn.optim_arg_dynamic_lr.rst

    - **update_slots** (bool) - 如果为True，则更新累加器 :math:`h` 。默认值：True。

    .. include:: mindspore.nn.optim_arg_loss_scale.rst

    - **weight_decay** (Union[float, int]) - 要乘以权重的权重衰减值，必须大于等于0.0。默认值：0.0。

    **输入：**

    **grads** (tuple[Tensor]) - 优化器中 `params` 的梯度，形状（shape）与 `params` 相同。

    **输出：**

    Tensor[bool]，值为True。

    **异常：**

    - **TypeError** - `learning_rate` 不是int、float、Tensor、Iterable或 `LearningRateSchedule` 。
    - **TypeError** - `parameters` 的元素是 `Parameter` 或字典。
    - **TypeError** - `accum` 或 `loss_scale` 不是float。
    - **TypeError** - `update_slots` 不是bool。
    - **TypeError** - `weight_decay` 不是float或int。
    - **ValueError** - `loss_scale` 小于或等于0。
    - **ValueError** - `accum` 或 `weight_decay` 小于0。
