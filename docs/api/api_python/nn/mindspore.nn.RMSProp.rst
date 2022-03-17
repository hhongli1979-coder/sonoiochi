mindspore.nn.RMSProp
======================

.. py:class:: mindspore.nn.RMSProp(*args, **kwargs)

    均方根传播（RMSProp）算法的实现。

    根据RMSProp算法更新 `params`，算法详见 [http://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf] 第29页。
    公式如下：
    .. math::
        \begin{aligned}
            h_{t} &= \rho h_{t-1} + (1-\rho) g\odot g\\
            w_{t} &= w_{t_1} - \dfrac{\eta g}{\sqrt{h_{t}}}
        \end{aligned}

    :math:`h_t` 代表 `t` 时刻梯度平方的累积和，:math:`g` 代表 `grads` ，:math:`\eta` 代表 `learning_rate` ， :math:`w` 代表 `params` ，:math:`rho` 代表 `decay` 。

    .. note::
        .. include:: mindspore.nn.optim_note_weight_decay.rst

    **参数：**

    - **params** (Union[list[Parameter], list[dict]]) - 必须是 `Parameter` 组成的列表或字典组成的列表。当列表元素是字典时，字典的键可以是"params"、"lr"、"weight_decay"、"grad_centralization"和"order_params"：

      .. include:: mindspore.nn.optim_group_param.rst
      .. include:: mindspore.nn.optim_group_lr.rst
      .. include:: mindspore.nn.optim_group_weight_decay.rst
      .. include:: mindspore.nn.optim_group_gc.rst
      .. include:: mindspore.nn.optim_group_order.rst

    - **learning_rate** (Union[float, Tensor, Iterable, LearningRateSchedule]) - 默认值：0.1。

      .. include:: mindspore.nn.optim_arg_dynamic_lr.rst

    - **decay** (float) - 衰减率。必须大于等于0。默认值：0.9。
    - **momentum** (float) - Float类型的超参数，表示移动平均的动量（momentum）。必须大于等于0。默认值：0.0。
    - **epsilon** (float) - 将添加到分母中，以提高数值稳定性。取值大于0。默认值：1e-10。
    - **use_locking** (bool) - 是否对参数更新加锁保护。默认值：False。
    - **centered** (bool) - 如果为True，则梯度将通过梯度的估计方差进行归一。默认值：False。

    .. include:: mindspore.nn.optim_arg_loss_scale.rst

    - **weight_decay** (Union[float, int]) - 权重衰减（L2 penalty）。必须大于等于0。默认值：0.0。

    **输入：**

    - **gradients** （tuple[Tensor]） - `params` 的梯度，shape与 `params` 相同。

    **输出：**

    Tensor[bool]，值为True。

    **异常：**

    - **TypeError** - `learning_rate` 不是int、float、Tensor、Iterable或LearningRateSchedule。
    - **TypeError** - `decay` 、 `momentum` 、 `epsilon` 或 `loss_scale` 不是float。
    - **TypeError** - `parameters` 的元素不是Parameter或字典。
    - **TypeError** - `weight_decay` 不是float或int。
    - **TypeError** - `use_locking` 或 `centered` 不是bool。
    - **ValueError** - `epsilon` 小于或等于0。
    - **ValueError** - `decay` 或 `momentum` 小于0。
