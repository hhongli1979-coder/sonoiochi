import numpy as np

def nms(bboxs, thresh):
    x1, y1, x2, y2, scores = np.split(bboxs, 5, axis=1)
    x1 = bboxs[:, 0]
    y1 = bboxs[:, 1]
    x2 = bboxs[:, 2]
    y2 = bboxs[:, 3]
    scores = bboxs[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    num_dets = bboxs.shape[0]
    suppressed = np.zeros(num_dets, dtype=np.int32)
    keep = []
    for _i in range(num_dets):
        i = order[_i]
        if suppressed[i] == 1:
            continue
        keep.append(i)
        x1_i = x1[i]
        y1_i = y1[i]
        x2_i = x2[i]
        y2_i = y2[i]
        area_i = areas[i]
        for _j in range(_i + 1, num_dets):
            j = order[_j]
            if suppressed[j] == 1:
                continue
            x1_j = max(x1_i, x1[j])
            y1_j = max(y1_i, y1[j])
            x2_j = min(x2_i, x2[j])
            y2_j = min(y2_i, y2[j])
            w = max(0.0, x2_j - x1_j + 1)
            h = max(0.0, y2_j - y1_j + 1)
            inter = w*h
            overlap = inter / (area_i+areas[j]-inter)
            if overlap >= thresh:
                suppressed[j]=1
    return keep

if __name__ == "__main__":
    bbox = np.random.rand(10, 5)
    bbox[:, 2] += bbox[:, 0]
    bbox[:, 3] += bbox[:, 1]
    print(bbox)
    indices = nms(bbox, 0)
    print(indices)