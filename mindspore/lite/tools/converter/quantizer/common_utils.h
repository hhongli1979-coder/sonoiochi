
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_COMMON_UTILS_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_COMMON_UTILS_H

std::string kQuantInputScale = "quant_input_scale";
std::string kQuantInputZeroPoint = "quant_input_zeroPoint";
std::string kQuantInputMin = "quant_input_min";
std::string kQuantInputMax = "quant_input_max";
std::string kQuantInputNarrowRange = "quant_input_narrowRange";
std::string kQuantInputBitNum = "quant_input_bitNum";

std::string kQuantOutputScale = "quant_output_scale";
std::string kQuantOutputZeroPoint = "quant_output_zeroPoint";
std::string kQuantOutputMin = "quant_output_min";
std::string kQuantOutputMax = "quant_output_max";
std::string kQuantOutputNarrowRange = "quant_output_narrowRange";
std::string kQuantOutputBitNum = "quant_output_bitNum";

std::string kQuantType = "QuantType";
std::string kInputTensorDataType = "InputTensorDataType";


#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_COMMON_UTILS_H
