mindspore.dataset.audio.PitchShift.rst
======================================

py:class:: mindspore.dataset.audio.PitchShift(self, sample_rate, n_steps, bins_per_octave=12, n_fft=512, win_length=None,
                                              hop_length=None, window=None)

    将波形的音调移动n_steps步长。

    参数:
        - **sample_rate** (int, 可选) - 波形的采样频率。
        - **n_steps** (int, 可选) - 移动波形的步长。
        - **bins_per_octave** (int, 可选) - 每倍频程的步长。默认值：12。
        - **n_fft** (int, 可选) - FFT的大小，创建n_fft // 2 + 1个箱子。默认值：512。
        - **win_length** (int或None, 可选) - 窗口大小，如果为None，则将设置为n_fft。默认值：None。
        - **hop_length** (int或None, 可选) - STFT窗口之间的跃点长度，如果为None，则将设置为win_length//4。默认值：None。
        - **window** (WindowType或None, 可选) - 创建应用于每个帧/窗口的窗口tensor的函数。如果为None，则将设置为WindowType.HANN。默认值：WindowType.HANN。
      
    异常:
        - **TypeError** - 如果`sample_rate`的类型不为int。
        - **TypeError** - 如果`n_steps`的类型不为int。
        - **TypeError** - 如果`bins_per_octave`的类型不为int。
        - **TypeError** - 如果`n_fft`的类型不为int。
        - **TypeError** - 如果`win_length`的类型不为int或None。
        - **TypeError** - 如果`hop_length`的类型不为int或None。
        - **TypeError** - 如果`window'的类型不为 :class:`mindspore.dataset.audio.utils.WindowType` 或None。
        - **ValueError** - 如果`sample_rate`为负数。
        - **ValueError** - 如果`n_steps`为负数。
        - **ValueError** - 如果`bins_per_octave`为负数。
        - **ValueError** - 如果`n_fft`为负数。
        - **ValueError** - 如果`win_length`不是正数。
        - **ValueError** - 如果`hop_length`不是正数。
