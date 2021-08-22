from mindspore._checkparam import Validator
from mindspore import context
import mindspore.communication.management as D
from mindspore.context import ParallelMode
from mindspore.parallel._utils import _get_parallel_mode

__all__ = [
    "DPMPConfig",
    "EmbeddingDPMPConfig",
    "TransformerDPMPConfig"
]


class _Config:
    r""" A basic class of the configure"""

    def __str__(self):
        info = "[ParallelConfig]" + '\n'
        for k, v in self.__dict__.items():
            var_info = "{}:{}\n".format(k, v)
            info += var_info
        return info


class DPMPConfig(_Config):
    r"""
        DPMPConfig for the setting the data parallel and model parallel.

        Args:
            data_parallel (int): The data parallel way. Default: 1
            model_parallel (int): The model parallel way. Default: 1
        Supported Platforms:
            ``Ascend`` ``GPU``

        Examples:
            >>> config=DPMPConfig(data_parallel=1, model_parallel=1)
    """

    def __init__(self, data_parallel=1, model_parallel=1):
        Validator.check_positive_int(data_parallel, "data_parallel")
        Validator.check_positive_int(model_parallel, "model_parallel")
        self._data_parallel = data_parallel
        self._model_parallel = model_parallel

    @property
    def data_parallel(self):
        return self._data_parallel

    @data_parallel.setter
    def data_parallel(self, value):
        Validator.check_positive_int(value, "data_parallel")
        self._data_parallel = value

    @property
    def model_parallel(self):
        return self._model_parallel

    @model_parallel.setter
    def model_parallel(self, value):
        Validator.check_positive_int(value, "model_parallel")
        self._model_parallel = value


class _PPConfig(_Config):
    r"""
        PPConfig for the setting the data parallel, model parallel

        Args:
            pipeline_stage (int): The number of the pipeline stages. Default: 1
            micro_size (int): The model parallel way. Default: 1
        Supported Platforms:
            ``Ascend`` ``GPU``

        Examples:
            >>> config=_PPConfig(pipeline_stage=1, micro_size=1)
    """

    def __init__(self, pipeline_stage=1, micro_size=1):
        Validator.check_positive_int(pipeline_stage, "pipeline_stage")
        Validator.check_positive_int(micro_size, "micro_size")
        self._pipeline_stage = pipeline_stage
        self._micro_size = micro_size

    @property
    def pipeline_stage(self):
        return self._pipeline_stage

    @pipeline_stage.setter
    def pipeline_stage(self, value):
        Validator.check_positive_int(value, "pipeline_stage")
        self._pipeline_stage = value
        context.set_auto_parallel_context(pipeline_stages=value)

    @property
    def micro_size(self):
        return self._micro_size

    @micro_size.setter
    def micro_size(self, value):
        Validator.check_positive_int(value, "micro_size")
        self._micro_size = value


class EmbeddingDPMPConfig(_Config):
    r"""
        EmbeddingDPMPConfig for the setting the data parallel, model parallel and embedding parallel.

        Args:
            data_parallel (int): The data parallel way. Default: 1
            model_parallel (int): The model parallel way. Default: 1
            vocab_emb_dp (bool): Shard embedding in model parallel or data parallel. Default: True

        Supported Platforms:
            ``Ascend`` ``GPU``

        Examples:
            >>> config=EmbeddingDPMPConfig(data_parallel=1, model_parallel=1, vocab_emb_dp=True)
    """

    def __init__(self, data_parallel=1, model_parallel=1, vocab_emb_dp=True):
        self._dp_mp_config = DPMPConfig(data_parallel=data_parallel, model_parallel=model_parallel)
        Validator.check_bool(vocab_emb_dp, "vocab_emb_dp")
        self._vocab_emb_dp = vocab_emb_dp

    @property
    def data_parallel(self):
        return self._dp_mp_config.data_parallel

    @data_parallel.setter
    def data_parallel(self, value):
        self._dp_mp_config.data_parallel = value

    @property
    def model_parallel(self):
        return self._dp_mp_config.model_parallel

    @model_parallel.setter
    def model_parallel(self, value):
        self._dp_mp_config.model_parallel = value

    @property
    def vocab_emb_dp(self):
        return self._vocab_emb_dp

    @vocab_emb_dp.setter
    def vocab_emb_dp(self, value):
        Validator.check_bool(value, "vocab_emb_dp")
        self._vocab_emb_dp = value

    @property
    def dp_mp_config(self):
        r"""
            To obtain the DPMPlConfig for the setting the data parallel, model parallel

            Supported Platforms:
                ``Ascend`` ``GPU``

            Examples:
                >>> config=EmbeddingDPMPConfig(data_parallel=1, model_parallel=1, vocab_emb_dp=True)
                >>> parallel_config = config.dp_mp_config
        """
        return self._dp_mp_config


class TransformerDPMPConfig(_Config):
    r"""
        TransformerDPMPConfig for the setting the global data parallel, model parallel and fusion group.
        The parallel configure setting.

        Note:
            Except the recompute argument, other arguments will not be effective when the user doesn't set
            auto_parallel_context to `SEMI_AUTO_PARALLEL` or `AUTO_PARALLEL`.
            The micro_size must be greater then or equal to pipeline_stage. The data_parallel\*model_parallel
            \*pipeline_stage must be equal to the deivce. When setting the pipeline stage and
            optimizer_shard, the config will overwrite the auto_parallel_context.


        Args:
            data_parallel (int): The data parallel way. Default: 1
            model_parallel (int): The model parallel way. Default: 1
            pipeline_stage (int): The number of the pipeline stage. Should be a positive value. Default: 1.
            micro_size (int): The micore size of the batches for the pipeline training. Default: 1.
            optimizer_shard (bool): Whether to enable optimizer shard. Default False.
            gradient_aggregation_group (int): The fusion group size of the optimizer state sharding. Default: 4.
            recompute (bool): Enable recomputation of the transformer block or not. Default: False.
            vocab_emb_dp (bool): Shard embedding in model parallel or data parallel. Default: True

        Supported Platforms:
            ``Ascend`` ``GPU``

        Examples:
            >>> config=TransformerDPMPConfig(data_parallel=1, model_parallel=1)
    """

    def __init__(self, data_parallel=1, model_parallel=1, pipeline_stage=1, micro_size=1, recompute=False,
                 optimizer_shard=False, gradient_aggregation_group=4, vocab_emb_dp=True):
        Validator.check_bool(recompute, "recompute")
        Validator.check_bool(optimizer_shard, "optimizer_shard")
        Validator.check_positive_int(gradient_aggregation_group, "gradient_aggregation_group")
        self._embed_dp_mp_config = EmbeddingDPMPConfig(data_parallel=data_parallel, model_parallel=model_parallel,
                                                       vocab_emb_dp=vocab_emb_dp)
        self._pp_config = _PPConfig(pipeline_stage=pipeline_stage, micro_size=micro_size)
        self._recompute = recompute
        self._optimizer_shard = optimizer_shard
        self._gradient_aggregation_group = gradient_aggregation_group

    @property
    def recompute(self):
        return self._recompute

    @recompute.setter
    def recompute(self, value):
        Validator.check_bool(value, "recompute")
        self._recompute = value

    @property
    def vocab_emb_dp(self):
        return self._embed_dp_mp_config.vocab_emb_dp

    @vocab_emb_dp.setter
    def vocab_emb_dp(self, value):
        self._embed_dp_mp_config.vocab_emb_dp = value

    @property
    def gradient_aggregation_group(self):
        return self._gradient_aggregation_group

    @gradient_aggregation_group.setter
    def gradient_aggregation_group(self, value):
        Validator.check_positive_int(value, "gradient_aggregation_group")
        self._gradient_aggregation_group = value

    @property
    def micro_size(self):
        return self._pp_config.micro_size

    @micro_size.setter
    def micro_size(self, value):
        self._pp_config.micro_size = value

    @property
    def model_parallel(self):
        return self._embed_dp_mp_config.model_parallel

    @model_parallel.setter
    def model_parallel(self, value):
        self._embed_dp_mp_config.model_parallel = value

    @property
    def data_parallel(self):
        return self._embed_dp_mp_config.data_parallel

    @data_parallel.setter
    def data_parallel(self, value):
        self._embed_dp_mp_config.data_parallel = value

    @property
    def pipeline_stage(self):
        return self._pp_config.pipeline_stage

    @pipeline_stage.setter
    def pipeline_stage(self, value):
        self._pp_config.pipeline_stage = value

    @property
    def optimizer_shard(self):
        return self._optimizer_shard

    @optimizer_shard.setter
    def optimizer_shard(self, value):
        Validator.check_bool(value, "optimizer_shard")
        self._optimizer_shard = value
        context.set_auto_parallel_context(optimizer_shard=value)

    @property
    def embedding_dp_mp_config(self):
        r"""
            To obtain the EmbeddingParallelConfig for the setting the data parallel, model parallel amd embedding
            parallel.

            Supported Platforms:
                ``Ascend`` ``GPU``

            Examples:
                >>> config=TransformerDPMPConfig(data_parallel=1, model_parallel=1, vocab_emb_dp=True)
                >>> parallel_config = config.embedding_dp_mp_config
        """
        return self._embed_dp_mp_config

    @property
    def dp_mp_config(self):
        r"""
            To obtain the EmbeddingParallelConfig for the setting the data parallel, model parallel amd embedding
            parallel.

            Supported Platforms:
                ``Ascend`` ``GPU``

            Examples:
                >>> config=TransformerDPMPConfig(data_parallel=1, model_parallel=1, vocab_emb_dp=True)
                >>> parallel_config = config.dp_mp_config
        """
        return self._embed_dp_mp_config.dp_mp_config


# In case the user doesn't pass a config as args.
default_transformer_config = TransformerDPMPConfig()
default_embedding_parallel_config = EmbeddingDPMPConfig()
default_dpmp_config = DPMPConfig()


def _check_config(config):
    """
       Check if micro_size >= pipeline_stage
    """
    # the config pipeline_stage is same with context.pipeline_stage
    pipeline_stage = context.get_auto_parallel_context("pipeline_stages")
    if hasattr(config, 'pipeline_stage') and pipeline_stage != config.pipeline_stage:
        raise ValueError(
            f"The pipeline stage {pipeline_stage} in auto_parallel_context is not equal to the pipeline_stage "
            f"{config.pipeline_stage}"
            f" in the config.")

    # make sure the following is in auto parallel mode
    is_auto_parallel = _get_parallel_mode() in (ParallelMode.SEMI_AUTO_PARALLEL, ParallelMode.AUTO_PARALLEL)
    if not is_auto_parallel:
        return

    device_num = D.get_group_size()
    optimizer_shard = context.get_auto_parallel_context("enable_parallel_optimizer")

    # dp * pp * pipeline_stage <= device_num
    if config.data_parallel * config.model_parallel * pipeline_stage > device_num:
        raise ValueError("The product of the data parallel {config.data_parallel},"
                         "model parallel {config.model_parallel}"
                         "pipeline stages {pipeline_stage}"
                         "should be less than device_num {device_num}")

    # the config optimizer_shard is same with context.optimizer_shard
    if hasattr(config, "optimizer_shard") and optimizer_shard != config.optimizer_shard:
        raise ValueError(f"The optimizer shard {optimizer_shard} in auto_parallel_context is not equal to the"
                         f"optimizer_shard {config.optimizer_shard} in the config")

    # pipeline_stage <= micro_size
    if hasattr(config, 'pipeline_stage') and hasattr(config,
                                                     'micro_size') and config.pipeline_stage < config.micro_size:
        raise ValueError(
            f"The pipeline stage {config.pipeline_stage} should be greater than the micro_size {config.micro_size}.")
