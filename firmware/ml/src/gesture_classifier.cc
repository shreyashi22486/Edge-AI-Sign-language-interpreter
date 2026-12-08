/**
 * @file    gesture_classifier.cc
 * @brief   TensorFlow Lite Micro inference of the gesture CNN (int8, CMSIS-NN kernels).
 */
#include "gesture_classifier.h"

#include <math.h>

#include "app_config.h"
#include "gesture_labels.h"
#include "gesture_model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace {

constexpr int kMaxRegisteredOps = 16;
using GestureOpResolver = tflite::MicroMutableOpResolver<kMaxRegisteredOps>;

/* Tensor arena in the 512 KB AXI SRAM (see linker/stm32h753zitx_flash.ld). */
alignas(16) uint8_t g_tensor_arena[APP_TENSOR_ARENA_BYTES] APP_AXI_SRAM_SECTION;

GestureOpResolver        *g_op_resolver = nullptr;
tflite::MicroInterpreter *g_interpreter = nullptr;
gesture_model_info_t      g_model_info  = {};

/* Static storage for objects created with placement-new (no heap use). */
alignas(GestureOpResolver) uint8_t        g_op_resolver_storage[sizeof(GestureOpResolver)];
alignas(tflite::MicroInterpreter) uint8_t g_interpreter_storage[sizeof(tflite::MicroInterpreter)];

/* Every operator a small CNN / MobileNet-style network (incl. Edge Impulse
 * exports) can produce. Unused ones only cost a little flash. */
bool register_ops(GestureOpResolver &resolver)
{
    return resolver.AddConv2D() == kTfLiteOk &&
           resolver.AddDepthwiseConv2D() == kTfLiteOk &&
           resolver.AddFullyConnected() == kTfLiteOk &&
           resolver.AddMaxPool2D() == kTfLiteOk &&
           resolver.AddAveragePool2D() == kTfLiteOk &&
           resolver.AddMean() == kTfLiteOk &&
           resolver.AddSoftmax() == kTfLiteOk &&
           resolver.AddReshape() == kTfLiteOk &&
           resolver.AddAdd() == kTfLiteOk &&
           resolver.AddMul() == kTfLiteOk &&
           resolver.AddPad() == kTfLiteOk &&
           resolver.AddRelu() == kTfLiteOk &&
           resolver.AddRelu6() == kTfLiteOk &&
           resolver.AddQuantize() == kTfLiteOk &&
           resolver.AddDequantize() == kTfLiteOk &&
           resolver.AddHardSwish() == kTfLiteOk;
}

int output_class_count(const TfLiteTensor *output)
{
    /* Accept [N] or [1, N]. */
    if (output->dims->size == 1)
    {
        return output->dims->data[0];
    }
    if (output->dims->size == 2 && output->dims->data[0] == 1)
    {
        return output->dims->data[1];
    }
    return -1;
}

}  // namespace

extern "C" gesture_classifier_status_t gesture_classifier_init(void)
{
    const tflite::Model *model = tflite::GetModel(g_gesture_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION)
    {
        return GESTURE_CLASSIFIER_ERR_SCHEMA_VERSION;
    }

    g_op_resolver = new (g_op_resolver_storage) GestureOpResolver();
    if (!register_ops(*g_op_resolver))
    {
        return GESTURE_CLASSIFIER_ERR_ALLOCATE_TENSORS;
    }

    g_interpreter = new (g_interpreter_storage)
        tflite::MicroInterpreter(model, *g_op_resolver, g_tensor_arena, sizeof(g_tensor_arena));

    if (g_interpreter->AllocateTensors() != kTfLiteOk)
    {
        g_interpreter = nullptr;
        return GESTURE_CLASSIFIER_ERR_ALLOCATE_TENSORS;
    }

    const TfLiteTensor *input = g_interpreter->input(0);
    if (input->type != kTfLiteInt8)
    {
        return GESTURE_CLASSIFIER_ERR_INPUT_TYPE;
    }
    /* Expect NHWC [1, H, W, 1] grayscale. */
    if (input->dims->size != 4 || input->dims->data[0] != 1 || input->dims->data[3] != 1 ||
        (uint32_t)(input->dims->data[1] * input->dims->data[2]) > APP_MAX_MODEL_INPUT_PIXELS)
    {
        return GESTURE_CLASSIFIER_ERR_INPUT_SHAPE;
    }

    const TfLiteTensor *output = g_interpreter->output(0);
    const int num_classes = output_class_count(output);
    if (num_classes <= 0 || (output->type != kTfLiteInt8 && output->type != kTfLiteFloat32))
    {
        return GESTURE_CLASSIFIER_ERR_OUTPUT_SHAPE;
    }
    if (num_classes != GESTURE_NUM_CLASSES)
    {
        return GESTURE_CLASSIFIER_ERR_LABEL_COUNT;
    }

    g_model_info.input_height     = (uint16_t)input->dims->data[1];
    g_model_info.input_width      = (uint16_t)input->dims->data[2];
    g_model_info.num_classes      = (uint16_t)num_classes;
    g_model_info.input_scale      = input->params.scale;
    g_model_info.input_zero_point = input->params.zero_point;
    g_model_info.arena_used_bytes = g_interpreter->arena_used_bytes();
    return GESTURE_CLASSIFIER_OK;
}

extern "C" const gesture_model_info_t *gesture_classifier_info(void)
{
    return &g_model_info;
}

extern "C" int8_t *gesture_classifier_input(void)
{
    return (g_interpreter != nullptr) ? g_interpreter->input(0)->data.int8 : nullptr;
}

extern "C" gesture_classifier_status_t gesture_classifier_run(gesture_prediction_t *prediction)
{
    if (g_interpreter == nullptr)
    {
        return GESTURE_CLASSIFIER_ERR_NOT_INITIALISED;
    }
    if (g_interpreter->Invoke() != kTfLiteOk)
    {
        return GESTURE_CLASSIFIER_ERR_INVOKE;
    }

    const TfLiteTensor *output = g_interpreter->output(0);
    int   best_index = 0;
    float best_prob  = -1.0f;

    for (int i = 0; i < g_model_info.num_classes; ++i)
    {
        const float prob = (output->type == kTfLiteInt8)
                               ? (output->data.int8[i] - output->params.zero_point) * output->params.scale
                               : output->data.f[i];
        if (prob > best_prob)
        {
            best_prob  = prob;
            best_index = i;
        }
    }

    float permille = roundf(best_prob * 1000.0f);
    permille = (permille < 0.0f) ? 0.0f : (permille > 1000.0f ? 1000.0f : permille);

    prediction->class_index         = (int16_t)best_index;
    prediction->confidence_permille = (uint16_t)permille;
    return GESTURE_CLASSIFIER_OK;
}

extern "C" const char *gesture_classifier_status_string(gesture_classifier_status_t status)
{
    switch (status)
    {
        case GESTURE_CLASSIFIER_OK:                   return "ok";
        case GESTURE_CLASSIFIER_ERR_SCHEMA_VERSION:   return "model schema version mismatch";
        case GESTURE_CLASSIFIER_ERR_ALLOCATE_TENSORS: return "AllocateTensors failed (arena too small or unsupported op)";
        case GESTURE_CLASSIFIER_ERR_INPUT_SHAPE:      return "model input must be [1,H,W,1]";
        case GESTURE_CLASSIFIER_ERR_INPUT_TYPE:       return "model input must be int8";
        case GESTURE_CLASSIFIER_ERR_OUTPUT_SHAPE:     return "model output must be [1,N] int8/float32";
        case GESTURE_CLASSIFIER_ERR_LABEL_COUNT:      return "model class count != gesture_labels.h";
        case GESTURE_CLASSIFIER_ERR_NOT_INITIALISED:  return "classifier not initialised";
        case GESTURE_CLASSIFIER_ERR_INVOKE:           return "Invoke failed";
        default:                                      return "unknown";
    }
}
