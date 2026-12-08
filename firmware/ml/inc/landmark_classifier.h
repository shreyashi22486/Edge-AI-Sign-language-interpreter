/**
 * @file    landmark_classifier.h
 * @brief   The two hand-keypoint models on the STM32 (TensorFlow Lite Micro, int8).
 *
 * The laptop sends the normalised keypoint features as float32 (see
 * docs/serial_protocol.md, messages 0x05 / 0x06). The board does the rest:
 *
 *   float features -> int8 quantisation -> two-hand MLP (if two hands are seen)
 *                  -> one-hand MLP (largest hand) -> decision -> class index
 *
 * Decision rule (identical to the website, gesture_web/server.py):
 *   two hands seen and the two-hand model says a sign (not "none") with
 *   >= LANDMARK_TWO_HAND_MIN_CONFIDENCE_PM  -> that sign
 *   otherwise                               -> the one-hand model's answer
 */
#ifndef LANDMARK_CLASSIFIER_H
#define LANDMARK_CLASSIFIER_H

#include <stddef.h>
#include <stdint.h>

#include "landmark_model_data.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    LANDMARK_CLASSIFIER_OK = 0,
    LANDMARK_CLASSIFIER_ERR_SCHEMA_VERSION,
    LANDMARK_CLASSIFIER_ERR_ALLOCATE_TENSORS,
    LANDMARK_CLASSIFIER_ERR_TENSOR_SHAPE,
    LANDMARK_CLASSIFIER_ERR_TENSOR_TYPE,
    LANDMARK_CLASSIFIER_ERR_NOT_INITIALISED,
    LANDMARK_CLASSIFIER_ERR_INVOKE,
} landmark_classifier_status_t;

typedef enum
{
    LANDMARK_MODEL_NONE     = 0,   /* no hand: nothing was run          */
    LANDMARK_MODEL_ONE_HAND = 1,
    LANDMARK_MODEL_TWO_HAND = 2,
} landmark_model_t;

typedef struct
{
    int16_t          class_index;          /* global index (gesture_labels.h) */
    uint16_t         confidence_permille;
    landmark_model_t model;                /* which model gave the answer     */
} landmark_decision_t;

typedef struct
{
    size_t  arena_used_bytes;
    float   input_scale;
    int32_t input_zero_point;
} landmark_model_info_t;

landmark_classifier_status_t landmark_classifier_init(void);

/**
 * @param one_hand  LANDMARK_ONE_HAND_INPUTS features of the largest hand
 * @param two_hand  LANDMARK_TWO_HAND_INPUTS features of both hands, or NULL (one hand seen)
 */
landmark_classifier_status_t landmark_classifier_decide(const float *one_hand, const float *two_hand,
                                                        landmark_decision_t *decision);

/** Runs one model only; class_index is the model's own output index. Used by the tests. */
landmark_classifier_status_t landmark_classifier_run(landmark_model_t model, const float *features,
                                                     landmark_decision_t *result);

const landmark_model_info_t *landmark_classifier_info(landmark_model_t model);

const char *landmark_classifier_status_string(landmark_classifier_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* LANDMARK_CLASSIFIER_H */
