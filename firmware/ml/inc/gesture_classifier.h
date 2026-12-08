/**
 * @file    gesture_classifier.h
 * @brief   C interface to the TensorFlow Lite Micro gesture CNN.
 *
 * Works with any int8-input model of shape [1, H, W, 1] whose output is a
 * [1, num_classes] probability vector (int8 or float32): both the model
 * trained by python/gesture_ml/train_model.py and an Edge Impulse
 * "TensorFlow Lite (int8 quantized)" export satisfy this.
 */
#ifndef GESTURE_CLASSIFIER_H
#define GESTURE_CLASSIFIER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    GESTURE_CLASSIFIER_OK = 0,
    GESTURE_CLASSIFIER_ERR_SCHEMA_VERSION,
    GESTURE_CLASSIFIER_ERR_ALLOCATE_TENSORS,
    GESTURE_CLASSIFIER_ERR_INPUT_SHAPE,
    GESTURE_CLASSIFIER_ERR_INPUT_TYPE,
    GESTURE_CLASSIFIER_ERR_OUTPUT_SHAPE,
    GESTURE_CLASSIFIER_ERR_LABEL_COUNT,
    GESTURE_CLASSIFIER_ERR_NOT_INITIALISED,
    GESTURE_CLASSIFIER_ERR_INVOKE,
} gesture_classifier_status_t;

typedef struct
{
    int16_t  class_index;
    uint16_t confidence_permille;
} gesture_prediction_t;

typedef struct
{
    uint16_t input_width;
    uint16_t input_height;
    uint16_t num_classes;
    float    input_scale;
    int32_t  input_zero_point;
    size_t   arena_used_bytes;
} gesture_model_info_t;

gesture_classifier_status_t gesture_classifier_init(void);

const gesture_model_info_t *gesture_classifier_info(void);

/** Pointer to the model's int8 input tensor (input_width * input_height bytes). */
int8_t *gesture_classifier_input(void);

gesture_classifier_status_t gesture_classifier_run(gesture_prediction_t *prediction);

const char *gesture_classifier_status_string(gesture_classifier_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* GESTURE_CLASSIFIER_H */
