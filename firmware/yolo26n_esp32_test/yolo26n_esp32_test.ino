#include <Arduino.h>
#include <cmath>
#include <cstring>
#include <new>
#include "esp_heap_caps.h"
#include "esp_timer.h"

// Bundled TFLite Micro headers (TensorFlowLite_ESP32)
#include "src/TensorFlowLite_ESP32/src/TensorFlowLite_ESP32.h"
#include "src/TensorFlowLite_ESP32/src/tensorflow/lite/micro/all_ops_resolver.h"
#include "src/TensorFlowLite_ESP32/src/tensorflow/lite/micro/micro_error_reporter.h"
#include "src/TensorFlowLite_ESP32/src/tensorflow/lite/micro/micro_interpreter.h"
#include "src/TensorFlowLite_ESP32/src/tensorflow/lite/micro/system_setup.h"
#include "src/TensorFlowLite_ESP32/src/tensorflow/lite/schema/schema_generated.h"

// Project YOLO26n mixed-precision model and 192x192x3 float32 test sample headers
#include "model_data.h"
#include "sample_data.h"

// ---------------------------------------------------------------------------
// Phase 2: ESP32-S3 Runtime & Memory Tuning Controls
// ---------------------------------------------------------------------------
// Copy g_yolo26n_model_data (~2.73 MB) from SPI Flash into 16-byte-aligned
// OPI PSRAM at boot so weight reads avoid SPI Flash XIP cache misses.
#ifndef CACHE_MODEL_IN_PSRAM
#define CACHE_MODEL_IN_PSRAM 1
#endif

// Run one warm-up Invoke() before timed samples (set 0 to skip during quick tests)
#ifndef ENABLE_WARMUP_PASS
#define ENABLE_WARMUP_PASS 1
#endif

// Keep at least 96 KB internal SRAM free for FreeRTOS, Serial/USB, Wi-Fi & camera DMA
constexpr size_t kInternalSramReserveBytes = 96 * 1024;
// Tight PSRAM arena target (768 KB covers ~668 KB actual usage with ~100 KB headroom),
// with automatic fallback to 1536 KB if AllocateTensors() requires more space.
constexpr size_t kPreferredPsramArenaSize = 768 * 1024;
constexpr size_t kFallbackPsramArenaSize = 1536 * 1024;

constexpr int kMaxDetections = 300;
constexpr int kNumAnchors = 756;

struct YoloDetection {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  int class_id;
  bool suppressed;
};

// Static post-processing buffers in internal SRAM (avoids heap fragmentation & large stack frames)
static YoloDetection s_candidates[kNumAnchors];
static YoloDetection s_detections[kMaxDetections];

// Tensor Arena & optional PSRAM-cached FlatBuffer model
static uint8_t* tensor_arena = nullptr;
static size_t allocated_arena_size = 0;
static const char* arena_mem_region = "NONE";

static uint8_t* psram_model_buffer = nullptr;
static const unsigned char* active_model_ptr = g_yolo26n_model_data;
static const char* model_mem_region = "Flash (XIP)";

// TFLite Micro globals (placement-new storage allows safe fallback reallocation if needed)
static tflite::MicroErrorReporter micro_error_reporter;
static tflite::ErrorReporter* error_reporter = &micro_error_reporter;
static const tflite::Model* model = nullptr;
alignas(alignof(tflite::MicroInterpreter)) static uint8_t
    interpreter_storage[sizeof(tflite::MicroInterpreter)];
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input_tensor = nullptr;
static TfLiteTensor* output_tensor = nullptr;
static tflite::AllOpsResolver resolver;

static void printRuntimeMemoryStats(const char* stage_label) {
  const size_t sram_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  const size_t sram_largest =
      heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  const size_t psram_free =
      psramFound() ? heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : 0;
  const size_t psram_largest =
      psramFound() ? heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : 0;

  Serial.printf("[MEM %s] Internal SRAM Free: %u B (largest block: %u B) | "
                "PSRAM Free: %u B (largest block: %u B)\n",
                stage_label,
                static_cast<unsigned int>(sram_free),
                static_cast<unsigned int>(sram_largest),
                static_cast<unsigned int>(psram_free),
                static_cast<unsigned int>(psram_largest));
}

static bool allocateArenaAndBuildInterpreter(size_t requested_bytes) {
  if (interpreter != nullptr) {
    interpreter->~MicroInterpreter();
    interpreter = nullptr;
  }
  if (tensor_arena != nullptr) {
    heap_caps_free(tensor_arena);
    tensor_arena = nullptr;
    allocated_arena_size = 0;
    arena_mem_region = "NONE";
  }

  const size_t sram_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  const size_t sram_largest =
      heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

  // Prefer internal SRAM only if the arena safely fits while keeping kInternalSramReserveBytes free
  const bool fits_in_sram = (sram_free > requested_bytes + kInternalSramReserveBytes) &&
                            (sram_largest >= requested_bytes);

  if (fits_in_sram) {
    tensor_arena = static_cast<uint8_t*>(
        heap_caps_aligned_alloc(16, requested_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (tensor_arena != nullptr) {
      arena_mem_region = "Internal SRAM";
    }
  }

  if (tensor_arena == nullptr && psramFound()) {
    tensor_arena = static_cast<uint8_t*>(
        heap_caps_aligned_alloc(16, requested_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (tensor_arena != nullptr) {
      arena_mem_region = "OPI PSRAM";
    }
  }

  if (tensor_arena == nullptr) {
    // Last-resort fallback if PSRAM is unavailable
    tensor_arena = static_cast<uint8_t*>(
        heap_caps_aligned_alloc(16, requested_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (tensor_arena != nullptr) {
      arena_mem_region = "Internal SRAM (fallback)";
    }
  }

  if (tensor_arena == nullptr) {
    Serial.printf("[ERROR] Failed to allocate %u-byte tensor arena!\n",
                  static_cast<unsigned int>(requested_bytes));
    return false;
  }

  allocated_arena_size = requested_bytes;
  interpreter = new (interpreter_storage) tflite::MicroInterpreter(
      model, resolver, tensor_arena, allocated_arena_size, error_reporter);

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.printf("[WARNING] AllocateTensors() failed with %u-byte arena in %s.\n",
                  static_cast<unsigned int>(allocated_arena_size), arena_mem_region);
    return false;
  }

  return true;
}

static float computeIoU(const YoloDetection& a, const YoloDetection& b) {
  const float xx1 = fmaxf(a.x1, b.x1);
  const float yy1 = fmaxf(a.y1, b.y1);
  const float xx2 = fminf(a.x2, b.x2);
  const float yy2 = fminf(a.y2, b.y2);

  const float w = fmaxf(0.0f, xx2 - xx1);
  const float h = fmaxf(0.0f, yy2 - yy1);
  const float inter = w * h;

  const float area_a = fmaxf(0.0f, a.x2 - a.x1) * fmaxf(0.0f, a.y2 - a.y1);
  const float area_b = fmaxf(0.0f, b.x2 - b.x1) * fmaxf(0.0f, b.y2 - b.y1);
  return inter / (area_a + area_b - inter + 1e-9f);
}

static int decodeYolo26nDetections(const TfLiteTensor* out_tensor,
                                   int& top_cls,
                                   float& top_score,
                                   float& top_cx,
                                   float& top_cy) {
  top_cls = -1;
  top_score = -1e9f;
  top_cx = 0.0f;
  top_cy = 0.0f;

  if (out_tensor == nullptr || out_tensor->dims == nullptr ||
      out_tensor->dims->size != 3 || out_tensor->dims->data[0] != 1) {
    Serial.println("[ERROR] Unexpected YOLO26n output tensor rank/batch dimension!");
    return 0;
  }

  const int expected_ch = 4 + kYolo26nNumClasses;
  const int dim1 = out_tensor->dims->data[1];
  const int dim2 = out_tensor->dims->data[2];

  const bool ch_first = (dim1 == expected_ch);
  const bool ch_last = (!ch_first && dim2 == expected_ch);
  if (!ch_first && !ch_last) {
    Serial.printf("[ERROR] Output channel mismatch: (%d, %d, %d), expected channel dim=%d\n",
                  out_tensor->dims->data[0], dim1, dim2, expected_ch);
    return 0;
  }

  const int num_anchors = ch_first ? dim2 : dim1;
  const float* out_data = out_tensor->data.f;

  auto getVal = [out_data, ch_first, num_anchors, expected_ch](int c, int a) -> float {
    return ch_first ? out_data[c * num_anchors + a] : out_data[a * expected_ch + c];
  };

  int cand_count = 0;
  float max_abs_coord = 0.0f;

  for (int a = 0; a < num_anchors; a++) {
    int best_cls = 0;
    float best_score = getVal(4, a);
    for (int c = 1; c < kYolo26nNumClasses; c++) {
      float sc = getVal(4 + c, a);
      if (sc > best_score) {
        best_score = sc;
        best_cls = c;
      }
    }

    if (best_score > top_score) {
      top_score = best_score;
      top_cls = best_cls;
      top_cx = getVal(0, a);
      top_cy = getVal(1, a);
    }

    if (best_score >= kYolo26nConfThreshold && cand_count < kNumAnchors) {
      const float cx = getVal(0, a);
      const float cy = getVal(1, a);
      const float bw = getVal(2, a);
      const float bh = getVal(3, a);

      if (!isfinite(cx) || !isfinite(cy) || !isfinite(bw) || !isfinite(bh) ||
          !isfinite(best_score)) {
        continue;
      }

      const float local_max = fmaxf(fmaxf(fabsf(cx), fabsf(cy)), fmaxf(fabsf(bw), fabsf(bh)));
      if (local_max > max_abs_coord) {
        max_abs_coord = local_max;
      }

      // Temporarily store center-wh in x1,y1,x2,y2 before optional scaling & clamping
      s_candidates[cand_count].x1 = cx;
      s_candidates[cand_count].y1 = cy;
      s_candidates[cand_count].x2 = bw;
      s_candidates[cand_count].y2 = bh;
      s_candidates[cand_count].score = best_score;
      s_candidates[cand_count].class_id = best_cls;
      s_candidates[cand_count].suppressed = false;
      cand_count++;
    }
  }

  if (cand_count == 0) {
    return 0;
  }

  const bool is_normalized = (max_abs_coord <= 1.5f);
  const float img_w = static_cast<float>(kYolo26nInputWidth);
  const float img_h = static_cast<float>(kYolo26nInputHeight);

  for (int i = 0; i < cand_count; i++) {
    float cx = s_candidates[i].x1;
    float cy = s_candidates[i].y1;
    float bw = s_candidates[i].x2;
    float bh = s_candidates[i].y2;

    if (is_normalized) {
      cx *= img_w;
      cy *= img_h;
      bw *= img_w;
      bh *= img_h;
    }

    s_candidates[i].x1 = fmaxf(0.0f, fminf(img_w, cx - bw * 0.5f));
    s_candidates[i].y1 = fmaxf(0.0f, fminf(img_h, cy - bh * 0.5f));
    s_candidates[i].x2 = fmaxf(0.0f, fminf(img_w, cx + bw * 0.5f));
    s_candidates[i].y2 = fmaxf(0.0f, fminf(img_h, cy + bh * 0.5f));
  }

  // Sort candidates in descending order by confidence score (in-place insertion sort)
  for (int i = 1; i < cand_count; i++) {
    YoloDetection key = s_candidates[i];
    int j = i - 1;
    while (j >= 0 && s_candidates[j].score < key.score) {
      s_candidates[j + 1] = s_candidates[j];
      j--;
    }
    s_candidates[j + 1] = key;
  }

  // Class-wise greedy NMS preserving descending score order
  int det_count = 0;
  for (int i = 0; i < cand_count; i++) {
    if (s_candidates[i].suppressed) {
      continue;
    }
    if (det_count < kMaxDetections) {
      s_detections[det_count++] = s_candidates[i];
    } else {
      break;
    }
    for (int j = i + 1; j < cand_count; j++) {
      if (s_candidates[j].suppressed ||
          s_candidates[j].class_id != s_candidates[i].class_id) {
        continue;
      }
      if (computeIoU(s_candidates[i], s_candidates[j]) > kYolo26nNmsIouThreshold) {
        s_candidates[j].suppressed = true;
      }
    }
  }

  return det_count;
}

void runBatchInferenceTest() {
  Serial.println("\n==================================================");
  Serial.printf("Running Batch Inference on %d Float32 Test Samples\n", kNumTestSamples);
  Serial.println("==================================================");

  const size_t expected_input_bytes =
      static_cast<size_t>(kSampleFloatCount) * sizeof(float);

  if (input_tensor->type != kTfLiteFloat32 || output_tensor->type != kTfLiteFloat32) {
    Serial.printf("[ERROR] Tensor dtype mismatch! Expected float32 (%d), got in=%d, out=%d.\n",
                  kTfLiteFloat32, input_tensor->type, output_tensor->type);
    return;
  }

  if (input_tensor->bytes != expected_input_bytes) {
    Serial.printf("[ERROR] Input size mismatch! Model expects %u bytes, sample_data.h provides %u bytes.\n",
                  static_cast<unsigned int>(input_tensor->bytes),
                  static_cast<unsigned int>(expected_input_bytes));
    return;
  }

#if ENABLE_WARMUP_PASS
  // Warm-up pass on Sample 0 so instruction/data caches are populated before timing
  Serial.println("Running warm-up Invoke() on Sample 0...");
  memcpy(input_tensor->data.f, g_test_samples[0], expected_input_bytes);
  int64_t warmup_start_us = esp_timer_get_time();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("[ERROR] Warm-up Invoke() failed!");
    return;
  }
  Serial.printf("Warm-up pass completed in %.2f ms\n",
                (esp_timer_get_time() - warmup_start_us) / 1000.0f);
#endif

  double total_latency_ms = 0.0;
  int total_detections = 0;
  int evaluated_samples = 0;

  for (int s = 0; s < kNumTestSamples; s++) {
    Serial.printf("\n[%02d/%02d] Ground Truth / File: %s\n",
                  s + 1, kNumTestSamples, kTestSampleLabels[s]);

    // Copy sample s (192x192x3 float32 NHWC) into input tensor
    memcpy(input_tensor->data.f, g_test_samples[s], expected_input_bytes);

    // Timed hardware inference pass
    int64_t start_us = esp_timer_get_time();
    TfLiteStatus invoke_status = interpreter->Invoke();
    int64_t elapsed_us = esp_timer_get_time() - start_us;

    if (invoke_status != kTfLiteOk) {
      Serial.printf("[ERROR] Invoke() failed on sample %d!\n", s);
      continue;
    }

    float latency_ms = elapsed_us / 1000.0f;
    total_latency_ms += latency_ms;
    evaluated_samples++;

    int top_cls = -1;
    float top_score = 0.0f;
    float top_cx = 0.0f;
    float top_cy = 0.0f;
    int det_count = decodeYolo26nDetections(
        output_tensor, top_cls, top_score, top_cx, top_cy);
    total_detections += det_count;

    if (det_count == 0) {
      Serial.println("   >> No pest detections above confidence threshold.");
    } else {
      for (int d = 0; d < det_count; d++) {
        const YoloDetection& det = s_detections[d];
        const char* cls_name = (det.class_id >= 0 && det.class_id < kYolo26nNumClasses)
                                   ? kYolo26nCategoryNames[det.class_id]
                                   : "Unknown";
        Serial.printf("   >> [%s] | Conf: %.2f%% | Box: (%.1f, %.1f, %.1f, %.1f) px\n",
                      cls_name, det.score * 100.0f, det.x1, det.y1, det.x2, det.y2);
      }
    }

    const char* top_name = (top_cls >= 0 && top_cls < kYolo26nNumClasses)
                               ? kYolo26nCategoryNames[top_cls]
                               : "None";
    Serial.printf("   Latency: %.2f ms | Detections: %d | Top Candidate: [%s] = %.2f%%\n",
                  latency_ms, det_count, top_name, top_score * 100.0f);
  }

  float avg_latency_ms =
      (evaluated_samples > 0) ? static_cast<float>(total_latency_ms / evaluated_samples) : 0.0f;
  float avg_fps = (avg_latency_ms > 0.0f) ? (1000.0f / avg_latency_ms) : 0.0f;

  Serial.println("\n==================================================");
  Serial.println("            BATCH BENCHMARK SUMMARY               ");
  Serial.println("==================================================");
  Serial.printf("Samples Evaluated       : %d\n", evaluated_samples);
  Serial.printf("Total Detections        : %d (Conf >= %.2f | NMS IoU <= %.2f)\n",
                total_detections, kYolo26nConfThreshold, kYolo26nNmsIouThreshold);
  Serial.printf("Average Inference Time  : %.2f ms\n", avg_latency_ms);
  Serial.printf("Effective Throughput    : %.3f FPS\n", avg_fps);
  Serial.println("==================================================");
  Serial.println("Type 'r' and press Enter in Serial Monitor to re-run.");
}

void setup() {
  Serial.begin(115200);
  delay(2000);  // Give Serial Monitor time to connect after boot/reset

  // Lock ESP32-S3 CPU to max 240 MHz before running inference
  setCpuFrequencyMhz(240);

  Serial.println("\n==================================================");
  Serial.println("   ESP32-S3 (N16R8) YOLO26n Mixed INT8/FP32 Test  ");
  Serial.println("==================================================");
  Serial.printf("CPU Frequency : %u MHz | Flash: %.1f MHz (mode=%d)\n",
                getCpuFrequencyMhz(),
                ESP.getFlashChipSpeed() / 1e6f,
                static_cast<int>(ESP.getFlashChipMode()));
#if defined(ESP_NN) || defined(CONFIG_NN_OPTIMIZED)
  Serial.println("SIMD / ESP-NN : ENABLED (ESP32-S3 PIE SIMD kernels active)");
#else
  Serial.println("SIMD / ESP-NN : DISABLED (TensorFlowLite_ESP32 scalar C++ reference kernels)");
#endif
#if defined(__OPTIMIZE_SIZE__)
  Serial.println("Compiler Opt  : -Os (size-optimized; add platform.local.txt with -O3 for faster loops)");
#elif defined(__OPTIMIZE__)
  Serial.println("Compiler Opt  : -O2/-O3 (speed-optimized)");
#else
  Serial.println("Compiler Opt  : -O0 (unoptimized)");
#endif

  printRuntimeMemoryStats("BOOT");

  tflite::InitializeTarget();

  // 1. Optional Phase 2 optimization: mirror model flatbuffer into OPI PSRAM to bypass SPI Flash XIP latency
  active_model_ptr = g_yolo26n_model_data;
  model_mem_region = "Flash (XIP)";
#if CACHE_MODEL_IN_PSRAM
  if (psramFound()) {
    const size_t psram_free_now = heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    const size_t min_psram_needed =
        static_cast<size_t>(g_yolo26n_model_data_len) + kFallbackPsramArenaSize + (512 * 1024);
    if (psram_free_now >= min_psram_needed) {
      psram_model_buffer = static_cast<uint8_t*>(
          heap_caps_aligned_alloc(16, g_yolo26n_model_data_len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
      if (psram_model_buffer != nullptr) {
        memcpy(psram_model_buffer, g_yolo26n_model_data, g_yolo26n_model_data_len);
        active_model_ptr = psram_model_buffer;
        model_mem_region = "OPI PSRAM (cached from Flash)";
      }
    }
  }
#endif

  // 2. Load FlatBuffer model
  model = tflite::GetModel(active_model_ptr);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[FATAL] Model schema version (%lu) != supported version (%d)!\n",
                  static_cast<unsigned long>(model->version()), TFLITE_SCHEMA_VERSION);
    while (true) delay(1000);
  }
  Serial.printf("Model loaded  : %u bytes in %s\n",
                static_cast<unsigned int>(g_yolo26n_model_data_len), model_mem_region);

  // 3. Allocate 16-byte-aligned Tensor Arena (SRAM if fits above 96 KB reserve, else OPI PSRAM)
  // Try tight 768 KB arena first, then automatically fall back to 1536 KB if needed.
  const size_t primary_arena = (kPreferredPsramArenaSize > kYolo26nTensorArenaSize)
                                   ? kPreferredPsramArenaSize
                                   : kYolo26nTensorArenaSize;
  bool allocated_ok = allocateArenaAndBuildInterpreter(primary_arena);
  if (!allocated_ok && kFallbackPsramArenaSize > primary_arena) {
    Serial.printf("Retrying AllocateTensors() with fallback arena (%u bytes)...\n",
                  static_cast<unsigned int>(kFallbackPsramArenaSize));
    allocated_ok = allocateArenaAndBuildInterpreter(kFallbackPsramArenaSize);
  }
  if (!allocated_ok) {
    Serial.println("[FATAL] AllocateTensors() failed! Increase kFallbackPsramArenaSize or check op support.");
    while (true) delay(1000);
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  // 4. Validate tensor types & input byte size
  const size_t expected_input_bytes =
      static_cast<size_t>(kSampleFloatCount) * sizeof(float);
  if (input_tensor->type != kTfLiteFloat32 || input_tensor->bytes != expected_input_bytes) {
    Serial.printf("[FATAL] Input tensor mismatch! type=%d (expected %d), bytes=%u (expected %u)\n",
                  input_tensor->type, kTfLiteFloat32,
                  static_cast<unsigned int>(input_tensor->bytes),
                  static_cast<unsigned int>(expected_input_bytes));
    while (true) delay(1000);
  }
  if (output_tensor->type != kTfLiteFloat32) {
    Serial.printf("[FATAL] Output tensor dtype mismatch! type=%d (expected %d)\n",
                  output_tensor->type, kTfLiteFloat32);
    while (true) delay(1000);
  }

  // 5. Print diagnostic tensor & memory stats
  Serial.printf("Tensor Arena  : %u / %u bytes used (region: %s)\n",
                static_cast<unsigned int>(interpreter->arena_used_bytes()),
                static_cast<unsigned int>(allocated_arena_size),
                arena_mem_region);
  printRuntimeMemoryStats("READY");
  Serial.printf("Input  Tensor : (%d, %d, %d, %d) | type=%d (FLOAT32=%d) | %u bytes\n",
                input_tensor->dims->data[0], input_tensor->dims->data[1],
                input_tensor->dims->data[2], input_tensor->dims->data[3],
                input_tensor->type, kTfLiteFloat32,
                static_cast<unsigned int>(input_tensor->bytes));
  Serial.printf("Output Tensor : (%d, %d, %d) | type=%d (FLOAT32=%d)\n",
                output_tensor->dims->data[0], output_tensor->dims->data[1],
                output_tensor->dims->data[2],
                output_tensor->type, kTfLiteFloat32);

  // 6. Execute full batch inference test across all samples
  runBatchInferenceTest();
}

void loop() {
  // Type 'r' in Serial Monitor to re-run the entire batch benchmark
  if (Serial.available() > 0) {
    char cmd = Serial.read();
    if (cmd == 'r' || cmd == 'R') {
      runBatchInferenceTest();
    }
  }
  delay(50);
}
