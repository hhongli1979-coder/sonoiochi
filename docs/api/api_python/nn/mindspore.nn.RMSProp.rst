mindspore.nn.RMSProp
======================

.. py:class:: mindspore.nn.RMSProp(params, learning_rate=0.1, decay=0.9, momentum=0.0, epsilon=1e-10, use_locking=False, centered=False, loss_scale=1.0, weight_decay=0.0)

    均方根传播（RMSProp）算法的实现。

    根据RMSProp算法更新 `params`，算法详见 [http://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf] 第29页。
    公式如下：
    .. math::
        \begin{aligned}
            \hline
            &\text{\textbf{Input:}}\ \eta\text{（学习率）,}\ w_0\text{（参数初值）,}\ f(w)\text{（目标函数）,} \ \beta{（动量系数）,}\\
            &\qquad\quad\ \lambda\text{（权重衰减）,}\ \rho\ \text{（$h$衰减）,}\ s_0,h_0\text{（累加器初值），}\ \epsilon\text{（平滑因子）} \\
            &\text{\textbf{Output:}}\ w_t\text{（输出参数）} \\
            \hline
            &\text{For}\ t\leftarrow 1\ \text{to}\ \dots \\
            &\qquad g\leftarrow\nabla_w f(w_{t-1}) \\
            &\qquad s_{t} \leftarrow \rho s_{t-1} + (1-\rho) g \\
            &\qquad h_{t} \leftarrow \rho h_{t-1} + (1-\rho) g\odot g \\
            &\qquad m_{t} \leftarrow \beta m_{t_1} + \dfrac{\eta g}{\sqrt{h_{t} - s_{t}^2 + \epsilon}} \\
            &\qquad w_{t} \leftarrow (1-\eta\lambda) w_{t-1} - m_{t} \\
            &\qquad \text{If converges then break} \\
            \hline
        \end{aligned}

    .. note::
        .. include:: mindspore.nn.optim_note_weight_decay.rst

    参数：
        - **params** (Union[list[Parameter], list[dict]]) - 必须是 `Parameter` 组成的列表或字典组成的列表。当列表元素是字典时，字典的键可以是"params"、"lr"、"weight_decay"、"grad_centralization"和"order_params"：

          .. include:: mindspore.nn.optim_group_param.rst
          .. include:: mindspore.nn.optim_group_lr.rst
          .. include:: mindspore.nn.optim_group_dynamic_weight_decay.rst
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

        - **weight_decay** (Union[float, int, Cell]) - 权重衰减（L2 penalty）。默认值：0.0。

          .. include:: mindspore.nn.optim_arg_dynamic_wd.rst

    输入：
        - **gradients** （tuple[Tensor]） - `params` 的梯度，shape与 `params` 相同。

    输出：
        Tensor[bool]，值为True。

    异常：
        - **TypeError** - `learning_rate` 不是int、float、Tensor、Iterable或LearningRateSchedule。
        - **TypeError** - `decay` 、 `momentum` 、 `epsilon` 或 `loss_scale` 不是float。
        - **TypeError** - `parameters` 的元素不是Parameter或字典。
        - **TypeError** - `weight_decay` 不是float或int。
        - **TypeError** - `use_locking` 或 `centered` 不是bool。
        - **ValueError** - `epsilon` 小于或等于0。
        - **ValueError** - `decay` 或 `momentum` 小于0。
