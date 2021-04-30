from gensim.models.word2vec import Word2Vec, Text8Corpus

import multiprocessing
import os
import numpy as np

from src.config import w2v_cfg


if __name__ == '__main__':
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    infile = os.path.join(w2v_cfg.train_data_dir, 'text8')
    eval_file = os.path.join(w2v_cfg.eval_data_dir, 'questions-words.txt')

    outfile = os.path.join(cur_dir, 'word2vec.model')
    
    corpus = Text8Corpus(infile)
    for i in range(20):
        model = Word2Vec(corpus, size=w2v_cfg.emb_size, window=w2v_cfg.window_size, 
                         min_count=w2v_cfg.min_count, negative=w2v_cfg.neg_sample_num, 
                         iter=i, workers=multiprocessing.cpu_count())
        print('training epoch:', i)
        wv = model.wv
        score, secs = wv.evaluate_word_analogies(eval_file, dummy4unknown=True)
        sec = secs[-1]
        total_correct = len(sec['correct'])
        print('total correct:', total_correct)
        print('total accuracy: %.2f%%' % (score * 100))
        print('==================================================')
    
    