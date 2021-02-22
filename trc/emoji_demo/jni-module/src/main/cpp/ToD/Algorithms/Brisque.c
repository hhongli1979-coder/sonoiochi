/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include <math.h>
#include <stdlib.h>

#include "Brisque_c.h"

typedef struct BrisqueSize {
    int height_;
    int width_;
} BSize;

float* CreateScaledGrayscaleFrgb(const float* rgb, int h, int w)
{
    float* gray_hw = NULL;
    gray_hw = (float*)malloc(sizeof(float) * h * w);
    for (int i = 0; i < h * w; i++) {
        const int i3 = i * 3;
        // number 0, 1, 2 is related to the channels of gray RGB image.
        gray_hw[i] = (CHANNEL_R_WEIGHT * rgb[i3 + 0] +
                      CHANNEL_G_WEIGHT * rgb[i3 + 1] +
                      CHANNEL_B_WEIGHT * rgb[i3 + 2]) / 255.0;
    }
    return gray_hw;
}

float* CreateResizedHalf(const float* gray, int h, int w)
{
    float* hs = NULL;
    int roundNum = 4;
    int step = 2;
    hs = (float*)malloc(h * w * roundNum / roundNum);
    const int w2 = w / 2;
    for (int i = 0; i < h; i += step) {
        const int i2 = i / 2;
        for (int j = 0; j < w; j += step) {
            const int j2 = j / 2;
            hs[i2 * w2 + j2] = gray[i * w + j];
        }
    }
    return hs;
}

float* CreateGaussianBlur(const float* gray, int h, int w)
{
    float* b = NULL;
    int boundNum = 4;
    b = (float*)malloc(h * w * boundNum);
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            b[i * w + j] = 0.0;
        }
    }
    const float s = 7.0 / 6.0;
    const float s2 = 2.0 * s * s;
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            for (int di = -3; di < boundNum; di++) {
                for (int dj = -3; dj < boundNum; dj++) {
                    int ki = i + di;
                    int kj = j + dj;
                    if ((ki < 0) || (ki >= h) || (kj < 0) || (kj >= w)) {
                        continue;
                    }
                    float r2 = di * di + dj * dj;
                    float k = expf(-r2 / s2) * 0.1173963;
                    b[i * w + j] += k * gray[ki * w + kj];
                }
            }
        }
    }
    return b;
}

void InplacePow2(float* gray, int h, int w)
{
    for (int i = 0; i < h * w; i++) {
        gray[i] *= gray[i];
    }
}

void InplaceSqrt(float* gray, int h, int w)
{
    for (int i = 0; i < h * w; i++) {
        gray[i] = sqrtf(gray[i]);
    }
}

void InplaceSub(float* a, const float* b, int h, int w)
{
    for (int i = 0; i < h * w; i++) {
        a[i] -= b[i];
    }
}

void InplaceDiv(float* a, const float* b, int h, int w)
{
    for (int i = 0; i < h * w; i++) {
        a[i] /= b[i];
    }
}

void InplaceMul(float* a, const float* b, int h, int w)
{
    for (int i = 0; i < h * w; i++) {
        a[i] *= b[i];
    }
}

void InplaceAddConst(float* a, float c, int h, int w)
{
    for (int i = 0; i < h * w; i++) {
        a[i] += c;
    }
}

float* CreateCopy(const float* gray, int h, int w)
{
    float* ret = NULL;
    ret = (float*)malloc(h * w * 4);
    for (int i = 0; i < h * w; i++) {
        ret[i] = gray[i];
    }
    return ret;
}

void AggdFit(const float* dis, BSize hw, double* _lsigma_best, double* _rsigma_best, double* _gamma_best)
{
    int h = hw.height_;
    int w = hw.width_;
    long int poscount = 0;
    long int negcount = 0;
    double possqsum = 0;
    double negsqsum = 0;
    double abssum = 0;
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            double pt = dis[i * w + j];
            if (pt > 0) {
                poscount++;
                possqsum += pt * pt;
                abssum += pt;
            } else if (pt < 0) {
                negcount++;
                negsqsum += pt * pt;
                abssum -= pt;
            }
        }
    }
    double lsigma_best = sqrt(negsqsum / negcount);
    double rsigma_best = sqrt(possqsum / poscount);

    double gammahat = lsigma_best / rsigma_best;
    long int totalcount = h * w;
    double rhat = abssum * abssum / totalcount / totalcount / ((negsqsum + possqsum) / totalcount);
    double g2 = gammahat * gammahat;
    double rhatnorm = rhat * (g2 * gammahat + 1) * (gammahat + 1) / (g2 + 1) / (g2 + 1);

    double prevgamma;
    double prevdiff = 1e10;
    double sampling = 0.001;
    for (double gam = 0.2; gam < 10; gam += sampling) {
        double tg2 = tgamma(2 / gam);
        double r_gam = tg2 * tg2 / (tgamma(1 / gam) * tgamma(3 / gam));
        double diff = fabs(r_gam - rhatnorm);
        if (diff > prevdiff) {
            break;
        }
        prevdiff = diff;
        prevgamma = gam;
    }
    *_lsigma_best = lsigma_best;
    *_rsigma_best = rsigma_best;
    *_gamma_best = prevgamma;
}

static float* CalShiftedStructdis(int* reqshift, int h, int w, float* structdis)
{
    float* shifted_structdis = NULL;
    const int c = 4;
    shifted_structdis = (float*)malloc(h * w * c);
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            if (i + reqshift[0] >= 0 && i + reqshift[0] < h && j + reqshift[1] >= 0 && j + reqshift[1] < w) {
                shifted_structdis[w * i + j] = structdis[w * (i + reqshift[0]) + j + reqshift[1]];
            } else {
                shifted_structdis[w * i + j] = 0.0;
            }
        }
    }
    return shifted_structdis;
}

static void FreePtr(float* unblurred_sigma, float* mu_sq, float* sigma, float* imdist_scaled, float* mu)
{
    free(unblurred_sigma);
    free(mu_sq);
    free(sigma);
    free(imdist_scaled);
    free(mu);
}

float* CreateBrisqueFeature(const float* orig_bw, int h, int w)
{
    float* featurevector = (float*)malloc(4 * 36);
    int featurevector_ix = 0;

    int scalenum = 2;  // number of times to scale the image
    for (int itr_scale = 1; itr_scale <= scalenum; itr_scale++) {
        float* imdist_scaled = NULL;
        if (itr_scale == 1) {
            imdist_scaled = CreateCopy(orig_bw, h, w);
        } else {
            imdist_scaled = CreateResizedHalf(orig_bw, h, w);
            h /= 2;
            w /= 2;
        }

        // calculating MSCN coefficients
        float* mu = CreateGaussianBlur(imdist_scaled, h, w);

        float* mu_sq = CreateCopy(mu, h, w);
        InplacePow2(mu_sq, h, w);

        // compute sigma (local sigma)
        float* unblurred_sigma = CreateCopy(imdist_scaled, h, w);
        InplacePow2(unblurred_sigma, h, w);
        float* sigma = CreateGaussianBlur(unblurred_sigma, h, w);
        InplaceSub(sigma, mu_sq, h, w);
        InplaceSqrt(sigma, h, w);
        InplaceAddConst(sigma, 1.0 / 255, h, w);

        float* structdis = CreateCopy(imdist_scaled, h, w);
        InplaceSub(structdis, mu, h, w);
        InplaceDiv(structdis, sigma, h, w);
        FreePtr(unblurred_sigma, mu_sq, sigma, imdist_scaled, mu);

        // Compute AGGD fit to MSCN image
        double lsigma_best, rsigma_best, gamma_best;

        BSize hw = {h, w};
        AggdFit(structdis, hw, &lsigma_best, &rsigma_best, &gamma_best);

        featurevector[featurevector_ix++] = gamma_best;
        featurevector[featurevector_ix++] = 0.5 * (lsigma_best * lsigma_best + rsigma_best * rsigma_best);

        // Compute paired product images
        // indices for orientations (H, V, D1, D2)
        int shifts[4][2] = {{0, 1}, {1, 0}, {1, 1}, {-1, 1}};

        for (int itr_shift = 1; itr_shift <= 4; itr_shift++) {
            // select the shifting index from the 2D array
            int* reqshift = shifts[itr_shift - 1];
            float* shifted_structdis = CalShiftedStructdis(reqshift, h, w, structdis);

            // calculate the products of the pairs
            InplaceMul(shifted_structdis, structdis, h, w);

            AggdFit(shifted_structdis, hw, &lsigma_best, &rsigma_best, &gamma_best);

            free(shifted_structdis);

            double constant = sqrt(tgamma(1 / gamma_best)) / sqrt(tgamma(3 / gamma_best));
            double meanparam =
                (rsigma_best - lsigma_best) * (tgamma(2 / gamma_best) / tgamma(1 / gamma_best)) * constant;

            featurevector[featurevector_ix++] = gamma_best;
            featurevector[featurevector_ix++] = meanparam;
            featurevector[featurevector_ix++] = lsigma_best * lsigma_best;
            featurevector[featurevector_ix++] = rsigma_best * rsigma_best;
        }
        free(structdis);
    }

    return featurevector;
}

float Brisque(float* hw_gray, int h, int w, const struct svm_model* model)
{
    float* features = CreateBrisqueFeature(hw_gray, h, w);

    // scaling the features
    const float min[36] = {0.336999, 0.019667,  0.23,     -0.125959, 0.000167, 0.000616,  0.231,    -0.125873,
                           0.000165, 0.0006,    0.241,    -0.128814, 0.000179, 0.000386,  0.243,    -0.13308,
                           0.000182, 0.000421,  0.436998, 0.016929,  0.247,    -0.200231, 0.000104, 0.000834,
                           0.257,    -0.200017, 0.000112, 0.000876,  0.257,    -0.155072, 0.000112, 0.000356,
                           0.258,    -0.154374, 0.000117, 0.000351};
    const float max[36] = {9.999411, 0.807472, 1.644021, 0.202917, 0.712384, 0.468672, 1.644021, 0.169548, 0.713132,
                           0.467896, 1.553016, 0.101368, 0.687324, 0.533087, 1.554016, 0.101,    0.689177, 0.533133,
                           3.639918, 0.800955, 1.096995, 0.175286, 0.755547, 0.39927,  1.095995, 0.155928, 0.751488,
                           0.402398, 1.041992, 0.093209, 0.623516, 0.532925, 1.042992, 0.093714, 0.621958, 0.534484};
    for (int i = 0; i < 36; i++) {
        features[i] = 2.0 * (features[i] - min[i]) / (max[i] - min[i]) - 1.0;
    }
    double* prob_est = malloc(sizeof(double) * model->nr_class);

    struct svm_node* nodes = NULL;
    nodes = (struct svm_node*)malloc(sizeof(struct svm_node) * 37);
    for (int i = 0; i < 36; i++) {
        nodes[i].index = i + 1;
        nodes[i].value = features[i];
    }
    nodes[36].index = -1;  // end
    float score = svm_predict_probability(model, nodes, prob_est);

    free(hw_gray);
    free(features);
    free(nodes);
    free(prob_est);

    return score;
}

// API FUnctions
float BrisqueFrgb(const float* hwcRgb, int h, int w, const struct svm_model* model)
{
    float* hw_gray = CreateScaledGrayscaleFrgb(hwcRgb, h, w);
    return Brisque(hw_gray, h, w, model);
}
