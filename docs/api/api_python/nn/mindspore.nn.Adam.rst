mindspore.nn.Adam
==================

.. py:class:: mindspore.nn.Adam(*args, **kwargs)

    Adaptive Moment Estimation (Adam)算法的实现。

    请参阅论文 `Adam: A Method for Stochastic Optimization <https://arxiv.org/abs/1412.6980>`_。

    伪代码如下：

    .. math::
        \begin{aligned}
            \hline
            &\text{\textbf{Input:}}\ \eta\text{（学习率）,}\ w_0\text{（参数初值）,}\ f(w)\text{（目标函数）,} \\
            &\qquad\quad\ \beta_1,\ \beta_2,\ \epsilon \\
            &\text{\textbf{Output:}}\ w_t\text{（输出参数）} \\
            \hline
            &m_0\leftarrow 0 \\
            &v_0\leftarrow 0 \\
            &\text{For}\ t\leftarrow 1\ \text{to}\ \dots \\
            &\qquad g\leftarrow\nabla_w f(w_{t-1}) \\
            &\qquad m_{t} \leftarrow \beta_1 m_{t-1} + (1 - \beta_1) g$ \\
            &\qquad v_{t} \leftarrow \beta_2 v_{t-1} + (1 - \beta_2) g\odot g\\
            $\qquad \alpha \leftarrow \eta \dfrac{\sqrt{1-\beta_2^{t-1}}{1-\beta_1^{t-1}} \\
            &\qquad w_{t} \leftarrow w_{t-1} - \alpha \dfrac{m_{t}}{\sqrt{v_{t}} + \epsilon} \\
            &\qquad \text{If converges then break} \\
            \hline
        \end{aligned}

    .. note::
        .. include:: mindspore.nn.optim_note_sparse.rst

        .. include:: mindspore.nn.optim_note_weight_decay.rst

    **参数：**

    - **params** (Union[list[Parameter], list[dict]]) - 必须是 `Parameter` 组成的列表或字典组成的列表。当列表元素是字典时，字典的键可以是"params"、"lr"、"weight_decay"、"grad_centralization"和"order_params"：

      .. include:: mindspore.nn.optim_group_param.rst
      .. include:: mindspore.nn.optim_group_lr.rst
      .. include:: mindspore.nn.optim_group_weight_decay.rst
      .. include:: mindspore.nn.optim_group_gc.rst
      .. include:: mindspore.nn.optim_group_order.rst

    - **learning_rate** (Union[float, Tensor, Iterable, LearningRateSchedule]): 默认值：1e-3。

      .. include:: mindspore.nn.optim_arg_dynamic_lr.rst

    - **beta1** (float) - `moment1` 的指数衰减率。参数范围（0.0,1.0）。默认值：0.9。
    - **beta2** (float) - `moment2` 的指数衰减率。参数范围（0.0,1.0）。默认值：0.999。
    - **eps** (float) - 将添加到分母中，以提高数值稳定性。必须大于0。默认值：1e-8。
    - **use_locking** (bool) - 是否对参数更新加锁保护。如果为True，则 `w` 、`m` 和 `v` 的tensor更新将受到锁的保护。如果为False，则结果不可预测。默认值：False。
    - **use_nesterov** (bool) - 是否使用Nesterov Accelerated Gradient (NAG)算法更新梯度。如果为True，使用NAG更新梯度。如果为False，则在不使用NAG的情况下更新梯度。默认值：False。
    - **weight_decay** (float) - 权重衰减（L2 penalty）。必须大于等于0。默认值：0.0。

    .. include:: mindspore.nn.optim_arg_loss_scale.rst

    **输入：**

    - **gradients** (tuple[Tensor]) - `params` 的梯度，形状（shape）与 `params` 相同。

    **输出：**

    Tensor[bool]，值为True。

    **异常：**

    - **TypeError** - `learning_rate` 不是int、float、Tensor、Iterable或LearningRateSchedule。
    - **TypeError** - `parameters` 的元素不是Parameter或字典。
    - **TypeError** - `beta1` 、`beta2` 、 `eps` 或 `loss_scale` 不是float。
    - **TypeError** - `weight_decay` 不是float或int。
    - **TypeError** - `use_locking` 或 `use_nesterov` 不是bool。
    - **ValueError** - `loss_scale` 或 `eps` 小于或等于0。
    - **ValueError** - `beta1` 、`beta2` 不在（0.0,1.0）范围内。
    - **ValueError** - `weight_decay` 小于0。


    .. include:: mindspore.nn.optim_target_unique_for_sparse.rst
