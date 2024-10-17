# Copyright 2024 Huawei Technologies Co., Ltd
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
Generates C++ header/source code for mindspore Tensor API documentations.
"""

import os
import template
from template import Template
import gen_constants as K
from gen_utils import save_file, get_description_dict
from base_generator import BaseGenerator


class TensorApiDocGenerator(BaseGenerator):
    """
    Generates C++ functional map header files for graph mode.
    """

    def __init__(self):
        """
        Initializes the generator with templates for the functional map.
        """
        self.tensor_doc_api_header_template = template.TENSOR_API_DOC_HEADER_TEMPLATE
        self.tensor_doc_api_cc_template = template.TENSOR_API_DOC_CC_TEMPLATE

        self.docstr_def_template = Template(
            'extern const std::string k${api_name}Doc;'
        )

        self.docstr_init_template = Template(
            'const std::string k${api_name}Doc = R"(${description})";\n'
        )

    def generate(self, work_path, doc_yaml_data):
        tensor_api_dict = get_description_dict(doc_yaml_data)
        docstr_def_str, doc_init_statements = self._get_docstrs_def(tensor_api_dict)
        tensor_api_doc_h = self.tensor_doc_api_header_template.replace(doc_def=docstr_def_str)
        tensor_api_doc_cc = self.tensor_doc_api_cc_template.replace(doc_init_statements=doc_init_statements)

        save_path = os.path.join(work_path, os.path.join(work_path, K.TENSOR_FUNC_REGISTER_PATH))
        save_file(save_path, "tensor_api_doc.h", tensor_api_doc_h)
        save_file(save_path, "tensor_api_doc.cc", tensor_api_doc_cc)

    def _get_docstrs_def(self, tensor_api_dict):
        api_def_str = ''
        api_init_statements = ''
        for api_name, api_doc in tensor_api_dict.items():
            parsed_api_name = api_name.capitalize()
            api_def_str += self.docstr_def_template.replace(api_name=parsed_api_name)

            api_init_statements += self.docstr_init_template.replace(api_name=parsed_api_name, description=api_doc)
            api_def_str += template.NEW_LINE
        return api_def_str, api_init_statements
