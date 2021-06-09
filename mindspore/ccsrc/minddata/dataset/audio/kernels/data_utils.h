#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_DATA_UTILS_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_DATA_UTILS_H_


#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/util/status.h"
namespace mindspore {
namespace dataset {


/// \brief Design biquad lowpass filter and perform filtering.  Similar to SoX implementation.
/// \param b0: numerator coefficient of current input, x[n]
/// \param b1: numerator coefficient of input one time step ago x[n-1]
/// \param b2: numerator coefficient of input two time steps ago x[n-2]
/// \param a0: denominator coefficient of current output y[n], typically 1
/// \param a1: denominator coefficient of current output y[n-1]
/// \param a2: denominator coefficient of current output y[n-2]
/// \param output: Filtered audio waveform of dimension of '(..., time)'
Status Biquad(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output,
                    float_t b0, float_t b1, float_t b2, float_t a0, float_t a1, float_t a2);

/// \brief Perform an IIR filter by evaluating difference equation.
/// \param waveform: audio waveform of dimension of ``(..., time)``.  Must be normalized to -1 to 1.
/// \param a_coeffs: denominator coefficients of difference equation of dimension of ``(n_order + 1)``.
///                                     Lower delays coefficients are first, e.g. ``[a0, a1, a2, ...]``.
///                                     Must be same size as b_coeffs (pad with 0's as necessary).
/// \param b_coeffs: numerator coefficients of difference equation of dimension of ``(n_order + 1)``.
///                                     Lower delays coefficients are first, e.g. ``[b0, b1, b2, ...]``.
///                                     Must be same size as a_coeffs (pad with 0's as necessary).
/// \param clamp: If ``True``, clamp the output signal to be in the range [-1, 1] (Default: ``True``)
/// \param output: Waveform with dimension of ``(..., time)``.
Status Lfilter(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output,
                    const std::shared_ptr<Tensor> &a_coeffs, const std::shared_ptr<Tensor> &b_coeffs, bool clamp = true);
    
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_DATA_UTILS_H_