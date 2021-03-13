import mindspore.nn as nn
from mindspore import load_checkpoint, load_param_into_net
from src.rerank_albert_xxlarge import Rerank_Albert
from src.rerank_downstream import Rerank_Downstream


class Reranker(nn.Cell):
    def __init__(self, batch_size, encoder_ck_file, downstream_ck_file):
        super(Reranker, self).__init__(auto_prefix=False)

        self.encoder = Rerank_Albert(batch_size)
        param_dict = load_checkpoint(encoder_ck_file)
        not_load_params_1 = load_param_into_net(self.encoder, param_dict)
        print(f"not loaded albertt: {not_load_params_1}")

        self.no_answer_mlp = Rerank_Downstream()
        param_dict = load_checkpoint(downstream_ck_file)
        not_load_params_2 = load_param_into_net(self.no_answer_mlp, param_dict)
        print(f"not loaded downstream: {not_load_params_2}")

    def construct(self, input_ids, attn_mask, token_type_ids):
        state = self.encoder(input_ids, attn_mask, token_type_ids)
        state = state[:, 0, :]

        no_answer = self.no_answer_mlp(state)
        return no_answer