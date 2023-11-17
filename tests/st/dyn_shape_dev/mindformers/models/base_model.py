# Copyright 2023 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""
BaseModel
"""
from mindspore import nn

from mindformers.generation import GeneratorMixin
from .base_config import BaseConfig
from ..tools.logger import logger


class BaseModel(nn.Cell, GeneratorMixin):
    """
    The base model that contains the class method `from_pretained` and `save_pretrained`, any new model that should
    inherit the class.

    Note:
        GeneratorMixin provides the method `generate` that enable the generation for nlp models.

    Args:
        config(BaseConfig): The model configuration that inherits the `BaseConfig`.
    """
    _support_list = []
    _model_type = 0
    _model_name = 1

    def __init__(self, config: BaseConfig, **kwargs):
        super(BaseModel, self).__init__(**kwargs)
        self.config = config
        self.default_checkpoint_download_path = None

    @classmethod
    def show_support_list(cls):
        """show_support_list method"""
        logger.info("support list of %s is:", cls.__name__)

    @classmethod
    def get_support_list(cls):
        """get_support_list method"""
        return cls._support_list

    def remove_type(self, config):
        """remove type caused by save’"""
        if isinstance(config, BaseConfig):
            config.pop("type")

        for key, val in config.items():
            if isinstance(val, BaseConfig):
                val.pop("type")
                config.update({key: val})

    def _inverse_parse_config(self, config):
        """
        Inverse parse config method, which builds yaml file content for model config.

        Args:
            config (BaseConfig): a model config inherited from BaseConfig.

        Returns:
            A model config, which follows the yaml content.
        """
        removed_list = []

        if not isinstance(config, BaseConfig):
            return config, removed_list

        class_name = config.__class__.__name__
        config.update({"type": class_name})

        for key, val in config.items():
            new_val, _ = self._inverse_parse_config(val)
            if not isinstance(new_val, (str, int, float, bool, BaseConfig)):
                removed_list.append((key, new_val))
                continue
            config.update({key: new_val})

        for key, _ in removed_list:
            config.pop(key)
        return config, removed_list

    def _wrap_config(self, config):
        """
        Wrap config function, which wraps a config to rebuild content of yaml file.

        Args:
            config (BaseConfig): a config processed by _inverse_parse_config function.

        Returns:
            A (config) dict for yaml.dump.
        """
        model_name = self.__class__.__name__
        return {"model": {"model_config": config.to_dict(), "arch": {"type": model_name}}}
