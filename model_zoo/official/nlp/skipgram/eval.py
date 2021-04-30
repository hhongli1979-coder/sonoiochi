import os, argparse
import numpy as np

from mindspore.train.serialization import load_param_into_net, load_checkpoint, save_checkpoint

from src.dataset import load_eval_data
from src.config import w2v_cfg
from src.utils import cal_top_k_similar, get_w2v_emb
from src.skipgram import SkipGram

parser = argparse.ArgumentParser(description='Evaluate SkipGram')
parser.add_argument('--checkpoint_path', type=str, default=None, help='checkpoint file path.')
parser.add_argument('--dictionary', type=str, default=None, help='Map word\'s identity number to word.')
args_opt = parser.parse_args()

if __name__ == '__main__':
    if args_opt.checkpoint_path is not None and args_opt.dictionary is not None:
        id2word = np.load(args_opt.dictionary, allow_pickle=True).item()  # dict()
        net = SkipGram(len(id2word), w2v_cfg.emb_size)
        load_param_into_net(net, load_checkpoint(args_opt.checkpoint_path))
        w2v_emb = get_w2v_emb(net, id2word)
    else:
        w2v_emb = np.load(os.path.join(w2v_cfg.w2v_emb_save_dir, 'w2v_emb.npy'), allow_pickle=True).item()  # dict()
    emb_list = list(w2v_emb.items())
    emb_matrix = np.array([item[1] for item in emb_list])  # vocab_size * emb_size
    
    samples = load_eval_data(w2v_cfg.eval_data_dir)  # dict(): {question type: sample list}
    target_embs = []
    labels = []
    ignores = []
    for sample_type in samples:
        type_k = samples[sample_type]
        for sample in type_k:
            try:
                vecs = [w2v_emb[w] for w in sample]
            except:
                continue
            vecs = [vec / np.linalg.norm(vec) for vec in vecs]  # l2-normalize
            target_embs.append((vecs[1] + vecs[2] - vecs[0]) / 3)  # average
            labels.append(sample[3])
            ignores.append([sample[0], sample[1], sample[2]])
    top_k_similar = cal_top_k_similar(np.array(target_embs), emb_matrix, k=5)

    correct_cnt = 0
    for i in range(len(top_k_similar)):
        label = labels[i]
        candidate_index = top_k_similar[i]
        ignore = ignores[i]
        for k in candidate_index:
            predicted = emb_list[k][0]
            if predicted not in ignore:  # ignore the word in the 'example'
                break
        if predicted == label:
            correct_cnt += 1
        print('predicted: %-15s label: %s'% (predicted, label))
    print("Total Accuracy: %.2f%%"% (correct_cnt / len(target_embs) * 100))
