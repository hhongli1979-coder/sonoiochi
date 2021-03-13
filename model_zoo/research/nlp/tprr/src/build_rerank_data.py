from src.data_utils import normalize_title, _largest_valid_index, convert_text_to_tokens, generate_mapping, InputFeatures, \
    Example, whitespace_tokenize
from tqdm import tqdm


MULTI_SEP_TOKENS_TOKENIZERS_SET = {"roberta", "camembert", "bart"}


def judge_para(data):
    for para, para_tokens in data["context"].items():
        if len(para_tokens) == 1:
            assert data['is_impossible'] is True
            return False
    return True


def judge_sp(data, sent_name2id, para2id):
    for sp in data['sp']:
        title = normalize_title(sp[0])
        name = normalize_title(sp[0]) + '_{}'.format(sp[1])
        if title in para2id and name not in sent_name2id:
            return False
    return True


def read_hotpot_examples(path_data):
    examples = []
    max_sent_cnt = 0
    failed = 0

    for _, data in enumerate(path_data):
        if not judge_para(data):
            failed += 1
            continue
        question = data['question']
        question = " ".join(whitespace_tokenize(question))
        question = question.strip()
        path = list(map(lambda x: normalize_title(x), data["context"].keys()))
        qid = data['qid']
        q_tokens = data['q_tokens']

        # -------------------------------------add para------------------------------------------------------------
        doc_tokens = []

        para_start_end_position = []
        title_start_end_position = []
        sent_start_end_position = []

        sent_names = []
        sent_name2id = {}
        para2id = {}

        for para, para_tokens in data["context"].items():
            sents = data["sents"][para]

            para = normalize_title(para)
            title_tokens = convert_text_to_tokens(para)[0]
            para_node_id = len(para_start_end_position)
            para2id[para] = para_node_id

            doc_offset = len(doc_tokens)
            doc_tokens += title_tokens
            doc_tokens += para_tokens

            title_start_end_position.append((doc_offset, doc_offset + len(title_tokens) - 1))

            doc_offset += len(title_tokens)
            para_start_end_position.append((doc_offset, doc_offset + len(para_tokens) - 1, para))

            for idx, sent in enumerate(sents):
                if sent[0] == -1 and sent[1] == -1:
                    continue
                sent_names.append([para, idx])  # local name
                sent_node_id = len(sent_start_end_position)
                sent_name2id[normalize_title(para) + '_{}'.format(str(idx))] = sent_node_id
                sent_start_end_position.append((doc_offset + sent[0],
                                                doc_offset + sent[1]))

        # add sp and ans
        sp_facts = []
        sup_fact_id = []
        for sp in sp_facts:
            name = normalize_title(sp[0]) + '_{}'.format(sp[1])
            if name in sent_name2id:
                sup_fact_id.append(sent_name2id[name])

        sup_para_id = set()  # use set
        if sp_facts:
            for para in list(zip(*sp_facts))[0]:
                para = normalize_title(para)
                if para in para2id:
                    sup_para_id.add(para2id[para])
        sup_para_id = list(sup_para_id)
        assert len(sup_para_id) <= 2

        example = Example(
            qas_id=qid,
            path=path,
            unique_id=qid + '_' + '_'.join(path),
            question_tokens=q_tokens,
            doc_tokens=doc_tokens,  # multi-para tokens w/o query
            sent_names=sent_names,
            sup_fact_id=sup_fact_id,  # global sent id
            sup_para_id=sup_para_id,  # global para id
            para_start_end_position=para_start_end_position,
            sent_start_end_position=sent_start_end_position,
            title_start_end_position=title_start_end_position,
            question_text=question)

        examples.append(example)
        max_sent_cnt = max(max_sent_cnt, len(sent_start_end_position))

    print(f"Maximum sentence cnt: {max_sent_cnt}")
    print(f'failed examples: {failed}')
    print(f'convert {len(examples)} examples successfully!')

    return examples


def convert_example_to_features(tokenizer, args, examples):
    features = []
    failed = 0
    marker = {'q': ['[q]', '[/q]'], 'para': ['<t>', '</t>'], 'sent': ['[s]']}

    for (example_index, example) in enumerate(tqdm(examples)):

        all_query_tokens = [tokenizer.cls_token, marker['q'][0]]
        tok_to_orig_index = [-1, -1]  # orig: query + doc tokens
        ques_orig_to_tok_index = []  # start position
        ques_orig_to_tok_back_index = []  # end position
        q_spans = []

        # -------------------------------------------for query---------------------------------------------
        for (idx, token) in enumerate(example.question_tokens):
            if tokenizer.__class__.__name__ in [
                "RobertaTokenizer",
                "LongformerTokenizer",
                "BartTokenizer",
                "RobertaTokenizerFast",
                "LongformerTokenizerFast",
                "BartTokenizerFast",
            ]:
                sub_tokens = tokenizer.tokenize(token, add_prefix_space=True)
            else:
                sub_tokens = tokenizer.tokenize(token)

            ques_orig_to_tok_index.append(len(all_query_tokens))
            for sub_token in sub_tokens:
                tok_to_orig_index.append(idx)
                all_query_tokens.append(sub_token)
            ques_orig_to_tok_back_index.append(len(all_query_tokens) - 1)

        all_query_tokens = all_query_tokens[:64 - 1]
        tok_to_orig_index = tok_to_orig_index[:64 - 1]
        assert len(tok_to_orig_index) == len(all_query_tokens)
        all_query_tokens.append(marker['q'][-1])
        tok_to_orig_index.append(-1)
        assert len(tok_to_orig_index) == len(all_query_tokens)
        q_spans.append((1, len(all_query_tokens) - 1))

        # ---------------------------------------add doc tokens------------------------------------------------
        all_doc_tokens = []
        orig_to_tok_index = []  # orig: token in doc
        orig_to_tok_back_index = []
        title_start_mapping, title_end_mapping = generate_mapping(len(example.doc_tokens),
                                                                  example.title_start_end_position)
        assert title_start_mapping[0] == 1
        sent_start_mapping, sent_end_mapping = generate_mapping(len(example.doc_tokens),
                                                                example.sent_start_end_position)

        all_doc_tokens += all_query_tokens
        assert len(tok_to_orig_index) == len(all_doc_tokens)

        for (idx, token) in enumerate(example.doc_tokens):
            if tokenizer.__class__.__name__ in [
                "RobertaTokenizer",
                "LongformerTokenizer",
                "BartTokenizer",
                "RobertaTokenizerFast",
                "LongformerTokenizerFast",
                "BartTokenizerFast",
            ]:
                sub_tokens = tokenizer.tokenize(token, add_prefix_space=True)
            else:
                sub_tokens = tokenizer.tokenize(token)

            if title_start_mapping[idx] == 1:
                all_doc_tokens.append(marker['para'][0])
                tok_to_orig_index.append(-1)
                assert len(tok_to_orig_index) == len(all_doc_tokens)

            # orig: position in doc tokens tok: global tokenized tokens (start)
            orig_to_tok_index.append(len(all_doc_tokens))
            for sub_token in sub_tokens:
                # orig: global position
                tok_to_orig_index.append(idx + len(example.question_tokens))
                all_doc_tokens.append(sub_token)
            orig_to_tok_back_index.append(len(all_doc_tokens) - 1)

            if title_end_mapping[idx] == 1:
                assert sent_end_mapping[idx] != 1
                all_doc_tokens.append(marker['para'][1])
                tok_to_orig_index.append(-1)
                assert len(tok_to_orig_index) == len(all_doc_tokens)

            if sent_end_mapping[idx] == 1:
                all_doc_tokens.append(marker['sent'][0])
                tok_to_orig_index.append(-1)
                assert len(tok_to_orig_index) == len(all_doc_tokens)

        assert len(tok_to_orig_index) == len(all_doc_tokens)

        # -----------------------------------for sentence-------------------------------------------------
        sentence_spans = []
        for sent_span in example.sent_start_end_position:
            sent_start_position = orig_to_tok_index[sent_span[0]]
            sent_end_position = orig_to_tok_back_index[sent_span[1]]
            assert all_doc_tokens[sent_end_position + 1] == marker['sent'][0]
            # including marker
            sentence_spans.append((sent_start_position, sent_end_position + 1))

        # -----------------------------------for para-------------------------------------------------------
        para_spans = []
        for title_span, para_span in zip(example.title_start_end_position, example.para_start_end_position):
            para_start_position = orig_to_tok_index[title_span[0]]
            para_end_position = orig_to_tok_back_index[para_span[1]]
            assert all_doc_tokens[para_start_position - 1] == marker['para'][0]
            # including [t] [s]

            if para_end_position + 1 < len(all_doc_tokens) and all_doc_tokens[para_end_position + 1] == \
                    marker['sent'][0]:
                para_spans.append((para_start_position - 1, para_end_position + 1, para_span[2]))
            else:
                assert marker['sent'][0] in all_doc_tokens[para_start_position - 1: para_end_position + 1]
                para_spans.append((para_start_position - 1, para_end_position, para_span[2]))

        # -----------------------------------remove sent > max seq length-----------------------------------------
        sent_max_index = _largest_valid_index(sentence_spans, args.seq_len)
        max_sent_cnt, max_para_cnt = len(sentence_spans), len(para_spans)

        if sent_max_index != len(sentence_spans):
            if sent_max_index == 0:
                failed += 0
                continue
            sentence_spans = sentence_spans[:sent_max_index]
            max_tok_length = sentence_spans[-1][1]  # max_tok_length [s]
            assert all_doc_tokens[max_tok_length] == marker['sent'][0]

            # max end index: max_tok_length
            para_max_index = _largest_valid_index(para_spans, max_tok_length + 1)
            if para_max_index == 0:  # only one para
                failed += 0
                continue
            if orig_to_tok_back_index[example.title_start_end_position[1][1]] + 1 >= max_tok_length:
                failed += 0
                continue
            max_para_span = para_spans[para_max_index]
            para_spans = para_spans[:para_max_index]
            para_spans.append((max_para_span[0], max_tok_length, max_para_span[2]))

            all_doc_tokens = all_doc_tokens[:max_tok_length + 1]
            assert max_tok_length <= args.seq_len - 1

        sentence_spans = sentence_spans[:min(max_sent_cnt, args.max_sent_num)]

        # ----------------------------------------Padding Document-----------------------------------------------------
        assert sentence_spans[-1][1] < args.seq_len
        assert para_spans[-1][1] == len(all_doc_tokens) - 1
        if len(all_doc_tokens) > args.seq_len:
            st, en, title = para_spans[-1]
            para_spans[-1] = (st, args.seq_len - 1, title)
            all_doc_tokens = all_doc_tokens[:args.seq_len - 1] + [marker['sent'][0]]

        doc_input_ids = tokenizer.convert_tokens_to_ids(all_doc_tokens)
        query_input_ids = tokenizer.convert_tokens_to_ids(all_query_tokens)

        doc_input_mask = [1] * len(doc_input_ids)
        doc_segment_ids = [0] * len(query_input_ids) + [1] * (len(doc_input_ids) - len(query_input_ids))

        doc_pad_length = args.seq_len - len(doc_input_ids)
        doc_input_ids += [0] * doc_pad_length
        doc_input_mask += [0] * doc_pad_length
        doc_segment_ids += [0] * doc_pad_length

        # Padding Question
        query_input_mask = [1] * len(query_input_ids)
        query_segment_ids = [0] * len(query_input_ids)

        query_pad_length = 64 - len(query_input_ids)
        query_input_ids += [0] * query_pad_length
        query_input_mask += [0] * query_pad_length
        query_segment_ids += [0] * query_pad_length

        # -----------------------------------for sp & para---------------------------------------------------
        # padding -> no answer

        features.append(
            InputFeatures(
                qas_id=example.qas_id,
                path=example.path,
                unique_id=example.qas_id + '_' + '_'.join(example.path),
                sent_names=example.sent_names,
                doc_tokens=all_doc_tokens,
                doc_input_ids=doc_input_ids,
                doc_input_mask=doc_input_mask,
                doc_segment_ids=doc_segment_ids,
                query_tokens=all_query_tokens,
                query_input_ids=query_input_ids,
                query_input_mask=query_input_mask,
                query_segment_ids=query_segment_ids,
                para_spans=para_spans,
                sent_spans=sentence_spans,
                token_to_orig_map=tok_to_orig_index)
        )
    return features





