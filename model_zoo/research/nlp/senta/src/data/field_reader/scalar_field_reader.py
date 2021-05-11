# -*- coding: utf-8 -*
"""
:py:class:`ScalarFieldReader`

"""
import numpy as np

from src.common.register import RegisterSet
from src.data.tokenizer.custom_tokenizer import CustomTokenizer


@RegisterSet.field_reader.register
class ScalarFieldReader():
    """单个标量的field_reader，直接返回数据本身（数据可以是单个数字，也可以是单个的明文字符，
    明文通过json文件中配置的vocab_path去进行转换），shape= [batch_size,1]
    """
    def __init__(self, field_config):
        """
        :param field_config:
        """
        # 换成2.7的语法试试
        self.field_config = field_config
        self.tokenizer = None  # 用来分词，需要各个子类实现
        self.token_embedding = None  # 用来生成embedding向量，需要各个子类实现

        if field_config.vocab_path and field_config.need_convert:
            self.tokenizer = CustomTokenizer(vocab_file=self.field_config.vocab_path)


    def convert_texts_to_ids(self, batch_text):
        """将一个batch的明文text转成id
        :param batch_text:
        :return:
        """
        src_ids = []
        for text in batch_text:
            src_id = text.split(" ")
            ## 因为是单个标量数据，所以直接取第0个就行
            if self.tokenizer and self.field_config.need_convert:
                scalar = self.tokenizer.covert_token_to_id(src_id[0])
            else:
                scalar = src_id[0]
            src_ids.append(scalar)

        return_list = []
        if self.field_config.data_type == 'float':
            return_list.append(np.array(src_ids).astype("float32").reshape([-1, 1]))

        elif self.field_config.data_type == 'int':
            return_list.append(np.array(src_ids).astype("int32").reshape([-1, 1]))

        return return_list


