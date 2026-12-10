#include "src/TensorFlowLite_ESP32/src/tensorflow/lite/experimental/microfrontend/lib/kiss_fft_common.h"

#define FIXED_POINT 16
namespace kissfft_fixed16 {
#include "src/TensorFlowLite_ESP32/src/third_party/kissfft/kiss_fft.c"
#include "src/TensorFlowLite_ESP32/src/third_party/kissfft/tools/kiss_fftr.c"
}  // namespace kissfft_fixed16
#undef FIXED_POINT
