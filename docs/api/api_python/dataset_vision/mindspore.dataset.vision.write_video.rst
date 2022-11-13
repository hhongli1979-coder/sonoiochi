mindspore.dataset.vision.write_video
====================================

.. py:function:: mindspore.dataset.vision.write_video(filename, visual_data, visual_fps, visual_codec, audio_data, audio_fps, audio_codec, video_options)

    将视频和音频数据写入视频文件。

    支持AVI, H264, H265, MOV, MP4, WMV文件格式。

    参数：
        - **filename** (str) - 要写入的文件的路径。
        - **visual_data** (Union[numpy.ndarray, mindspore.Tensor]) - 要写入的视频数据。
        - **visual_fps** (float) - 视频每秒的帧数。
        - **visual_codec** (str) - 视频编码器的名称。
        - **audio_data** (Union[numpy.ndarray, mindspore.Tensor]) - 要写入的音频数据。
        - **audio_fps** (int) - 音频每秒的采样率。
        - **audio_codec** (str) - 音频编码器的名称。
        - **video_options** (str) - 视频选项。
    异常：
        - **TypeError** - 如果 `filename` 不是str类型。
        - **TypeError** - 如果 `visual_data` 不是numpy.ndarray或mindspore.Tensor类型。
        - **TypeError** - 如果 `visual_fps` 不是float类型。
        - **TypeError** - 如果 `visual_codec` 不是str类型。
        - **TypeError** - 如果 `audio_data` 不是numpy.ndarray或mindspore.Tensor类型。
        - **TypeError** - 如果 `audio_fps` 不是float类型。
        - **TypeError** - 如果 `audio_codec` 不是str类型。
        - **TypeError** - 如果 `video_options` 不是map(str, float)类型。
        - **RuntimeError** - 如果 `filename` 不是普通文件。
        - **RuntimeError** - 如果 `visual_data` 的数据类型不是uint8类型。
        - **RuntimeError** - 如果 `visual_data` 的shape不是<T, H, W, 3>。
        - **RuntimeError** - 如果 `visual_fps` 小于1.0。
        - **RuntimeError** - 如果 `visual_codec` 不是一个有效的名称。
        - **RuntimeError** - 如果 `audio_data` 的数据类型不是int16或float类型。
        - **RuntimeError** - 如果 `audio_data` 的shape不是<C, L>。
        - **RuntimeError** - 如果 `audio_fps` 小于1。
        - **RuntimeError** - 如果 `audio_codec` 不是一个有效的名称。
