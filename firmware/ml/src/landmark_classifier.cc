/**
 * @file    landmark_classifier.cc
 * @brief   TensorFlow Lite Micro inference of the one-hand and two-hand keypoint MLPs.
 */
#include "landmark_classifier.h"

#include <math.h>

#include "app_config.h"
#include "gesture_labels.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace {

using LandmarkOpResolver = tflite::MicroMutableOpResolver<3>;

/* A dense network needs little scratch memory: both arenas fit in the DTCM. */
constexpr size_t kArenaBytes = APP_LANDMARK_ARENA_BYTES;

/* Arenas and interpreter storage are zero-initialised (.bss), not part of the flash image. */
alignas(16) uint8_t g_one_hand_arena[kArenaBytes];
alignas(16) uint8_t g_two_hand_arena[kArenaBytes];
alignas(tflite::MicroInterpreter) uint8_t g_one_hand_interpreter_storage[sizeof(tflite::MicroInterpreter)];
alignas(tflite::MicroInterpreter) uint8_t g_two_hand_interpreter_storage[sizeof(tflite::MicroInterpreter)];

struct ModelSlot
{
    const unsigned char      *data;
    int                       inputs;
    int                       outputs;
    uint8_t                  *arena;
    uint8_t                  *interpreter_storage;
    tflite::MicroInterpreter *interpreter;
    landmark_model_info_t     info;
};

ModelSlot g_one_hand = { g_one_hand_model_data, LANDMARK_ONE_HAND_INPUTS, LANDMARK_ONE_HAND_OUTPUTS,
                         g_one_hand_arena, g_one_hand_interpreter_storage, nullptr, {} };
ModelSlot g_two_hand = { g_two_hand_model_data, LANDMARK_TWO_HAND_INPUTS, LANDMARK_TWO_HAND_OUTPUTS,
                         g_two_hand_arena, g_two_hand_interpreter_storage, nullptr, {} };

alignas(LandmarkOpResolver) uint8_t g_resolver_storage[sizeof(LandmarkOpResolver)];
LandmarkOpResolver *g_resolver = nullptr;

int last_dim(const TfLiteTensor *t)
{
    /* Accept [N] or [1, N]. */
    if (t->dims->size == 1) return t->dims->data[0];
    if (t->dims->size == 2 && t->dims->data[0] == 1) return t->dims->data[1];
    return -1;
}

landmark_classifier_status_t init_slot(ModelSlot &slot)
{
    const tflite::Model *model = tflite::GetModel(slot.data);
    if (model->version() != TFLITE_SCHEMA_VERSION)
    {
        return LANDMARK_CLASSIFIER_ERR_SCHEMA_VERSION;
    }
    slot.interpreter = new (slot.interpreter_storage)
        tflite::MicroInterpreter(model, *g_resolver, slot.arena, kArenaBytes);
    if (slot.interpreter->AllocateTensors() != kTfLiteOk)
    {
        slot.interpreter = nullptr;
        return LANDMARK_CLASSIFIER_ERR_ALLOCATE_TENSORS;
    }
    const TfLiteTensor *input  = slot.interpreter->input(0);
    const TfLiteTensor *output = slot.interpreter->output(0);
    if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8)
    {
        slot.interpreter = nullptr;
        return LANDMARK_CLASSIFIER_ERR_TENSOR_TYPE;
    }
    if (last_dim(input) != slot.inputs || last_dim(output) != slot.outputs)
    {
        slot.interpreter = nullptr;
        return LANDMARK_CLASSIFIER_ERR_TENSOR_SHAPE;
    }
    slot.info.arena_used_bytes = slot.interpreter->arena_used_bytes();
    slot.info.input_scale      = input->params.scale;
    slot.info.input_zero_point = input->params.zero_point;
    return LANDMARK_CLASSIFIER_OK;
}

/* float feature -> int8, exactly as gesture_common.landmark_classifier.quantize_like_firmware(). */
inline int8_t quantize(float value, float scale, int32_t zero_point)
{
    const float q = roundf(value / scale) + (float)zero_point;
    return (int8_t)(q < -128.0f ? -128.0f : (q > 127.0f ? 127.0f : q));
}

landmark_classifier_status_t run_slot(ModelSlot &slot, const float *features, int *best, float *best_prob)
{
    if (slot.interpreter == nullptr)
    {
        return LANDMARK_CLASSIFIER_ERR_NOT_INITIALISED;
    }
    TfLiteTensor *input = slot.interpreter->input(0);
    for (int i = 0; i < slot.inputs; ++i)
    {
        input->data.int8[i] = quantize(features[i], slot.info.input_scale, slot.info.input_zero_point);
    }
    if (slot.interpreter->Invoke() != kTfLiteOk)
    {
        return LANDMARK_CLASSIFIER_ERR_INVOKE;
    }
    const TfLiteTensor *output = slot.interpreter->output(0);
    int best_index = 0;
    for (int i = 1; i < slot.outputs; ++i)            /* first maximum, like numpy.argmax */
    {
        if (output->data.int8[i] > output->data.int8[best_index])
        {
            best_index = i;
        }
    }
    *best      = best_index;
    *best_prob = (float)(output->data.int8[best_index] - output->params.zero_point) * output->params.scale;
    return LANDMARK_CLASSIFIER_OK;
}

uint16_t to_permille(float prob)
{
    const float pm = roundf(prob * 1000.0f);
    return (uint16_t)(pm < 0.0f ? 0.0f : (pm > 1000.0f ? 1000.0f : pm));
}

}  // namespace

extern "C" landmark_classifier_status_t landmark_classifier_init(void)
{
    g_resolver = new (g_resolver_storage) LandmarkOpResolver();
    if (g_resolver->AddFullyConnected() != kTfLiteOk || g_resolver->AddSoftmax() != kTfLiteOk ||
        g_resolver->AddReshape() != kTfLiteOk)
    {
        return LANDMARK_CLASSIFIER_ERR_ALLOCATE_TENSORS;
    }
    const landmark_classifier_status_t status = init_slot(g_one_hand);
    return (status != LANDMARK_CLASSIFIER_OK) ? status : init_slot(g_two_hand);
}

extern "C" landmark_classifier_status_t landmark_classifier_run(landmark_model_t model, const float *features,
                                                                landmark_decision_t *result)
{
    ModelSlot &slot = (model == LANDMARK_MODEL_TWO_HAND) ? g_two_hand : g_one_hand;
    int   best = 0;
    float prob = 0.0f;
    const landmark_classifier_status_t status = run_slot(slot, features, &best, &prob);
    if (status == LANDMARK_CLASSIFIER_OK)
    {
        result->class_index         = (int16_t)best;
        result->confidence_permille = to_permille(prob);
        result->model               = model;
    }
    return status;
}

extern "C" landmark_classifier_status_t landmark_classifier_decide(const float *one_hand, const float *two_hand,
                                                                   landmark_decision_t *decision)
{
    landmark_decision_t local;
    landmark_classifier_status_t status;

    if (two_hand != nullptr)
    {
        status = landmark_classifier_run(LANDMARK_MODEL_TWO_HAND, two_hand, &local);
        if (status != LANDMARK_CLASSIFIER_OK)
        {
            return status;
        }
        const int16_t global = g_two_hand_class_map[local.class_index];
        if (global != GESTURE_NONE_CLASS_INDEX &&
            local.confidence_permille >= LANDMARK_TWO_HAND_MIN_CONFIDENCE_PM)
        {
            *decision = { global, local.confidence_permille, LANDMARK_MODEL_TWO_HAND };
            return LANDMARK_CLASSIFIER_OK;
        }
    }

    status = landmark_classifier_run(LANDMARK_MODEL_ONE_HAND, one_hand, &local);
    if (status == LANDMARK_CLASSIFIER_OK)
    {
        *decision = { g_one_hand_class_map[local.class_index], local.confidence_permille, LANDMARK_MODEL_ONE_HAND };
    }
    return status;
}

extern "C" const landmark_model_info_t *landmark_classifier_info(landmark_model_t model)
{
    return (model == LANDMARK_MODEL_TWO_HAND) ? &g_two_hand.info : &g_one_hand.info;
}

extern "C" const char *landmark_classifier_status_string(landmark_classifier_status_t status)
{
    switch (status)
    {
        case LANDMARK_CLASSIFIER_OK:                   return "ok";
        case LANDMARK_CLASSIFIER_ERR_SCHEMA_VERSION:   return "landmark model schema version mismatch";
        case LANDMARK_CLASSIFIER_ERR_ALLOCATE_TENSORS: return "landmark AllocateTensors failed (raise APP_LANDMARK_ARENA_BYTES)";
        case LANDMARK_CLASSIFIER_ERR_TENSOR_SHAPE:     return "landmark model shape != landmark_model_data.h (re-run gt-export-landmarks)";
        case LANDMARK_CLASSIFIER_ERR_TENSOR_TYPE:      return "landmark model must have int8 input and output";
        case LANDMARK_CLASSIFIER_ERR_NOT_INITIALISED:  return "landmark classifier not initialised";
        case LANDMARK_CLASSIFIER_ERR_INVOKE:           return "landmark Invoke failed";
        default:                                       return "unknown";
    }
}
