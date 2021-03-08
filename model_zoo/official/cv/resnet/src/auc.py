import numpy as np
from sklearn import metrics
from scipy import interp
import mindspore.ops as P
from mindspore.nn.metrics import Metric


class AUCMetric(Metric):
    """
    Metric method
    """

    def __init__(self, class_num=10):
        super(AUCMetric, self).__init__()
        self.class_num = class_num
        self.softmax = P.Softmax()
        self.pred_probs = []
        self.true_labels = []

    def clear(self):
        """Clear the internal evaluation result."""
        self.pred_probs = []
        self.true_labels = []

    def update(self, *inputs):
        batch_predict = self.softmax(inputs[0]).asnumpy()
        batch_label = inputs[1].asnumpy()
        batch_label = np.eye(self.class_num)[batch_label]

        self.pred_probs.extend(batch_predict)
        self.true_labels.extend(batch_label)

    def eval(self):
        if len(self.true_labels) != len(self.pred_probs):
            raise RuntimeError('true_labels.size() is not equal to pred_probs.size()')
        all_label = np.vstack(self.true_labels)
        all_predict = np.vstack(self.pred_probs)
        auc = self.cal_auc1(all_label, all_predict)
        return auc

    def cal_auc1(self, y_label, y_score):
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(self.class_num):
            fpr[i], tpr[i], _ = metrics.roc_curve(y_label[:, i], y_score[:, i])
            roc_auc[i] = metrics.auc(fpr[i], tpr[i])
        # First aggregate all false positive rates
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(self.class_num)]))
        # Then interpolate all ROC curves at this points
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(self.class_num):
            mean_tpr += interp(all_fpr, fpr[i], tpr[i])
        # Finally average it and compute AUC
        mean_tpr /= self.class_num
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = metrics.auc(fpr["macro"], tpr["macro"])
        roc_auc = dict((k, round(v, 10)) for k, v in roc_auc.items())
        return roc_auc

    def cal_auc2(self, y_label, y_score):
        # Calculate the auc for each category
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(self.class_num):
            fpr[i], tpr[i], _ = metrics.roc_curve(y_label[:, i], y_score[:, i])
            roc_auc[i] = metrics.auc(fpr[i], tpr[i])

        fpr["micro"], tpr["micro"], _ = metrics.roc_curve(y_label.ravel(), y_score.ravel())
        roc_auc["micro"] = metrics.auc(fpr["micro"], tpr["micro"])
        return roc_auc
