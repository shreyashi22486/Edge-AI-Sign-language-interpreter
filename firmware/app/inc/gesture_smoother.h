/**
 * @file    gesture_smoother.h
 * @brief   Turns noisy per-frame predictions into stable, once-per-gesture words.
 *
 * - Predictions below the confidence threshold count as "unsure".
 * - A class becomes *stable* once it wins >= min_votes of the last window_size frames.
 * - A word is *committed* when the stable class changes to a gesture class.
 *   Holding a gesture therefore emits its word once; showing "none" (dropping
 *   the hand) re-arms it so the same word can be signed again.
 *
 * Mirrored 1:1 in python/gesture_common/gesture_smoother.py.
 */
#ifndef GESTURE_SMOOTHER_H
#define GESTURE_SMOOTHER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GESTURE_SMOOTHER_MAX_WINDOW   16U
#define GESTURE_SMOOTHER_MAX_CLASSES  32
#define GESTURE_SMOOTHER_NO_CLASS     (-1)

typedef struct
{
    uint8_t  window_size;
    uint8_t  min_votes;
    uint16_t min_confidence_permille;
    int16_t  none_class;

    int16_t  history[GESTURE_SMOOTHER_MAX_WINDOW];
    uint8_t  next_slot;
    uint8_t  filled;
    int16_t  latched_class;
} gesture_smoother_t;

typedef struct
{
    int16_t stable_class;      /* GESTURE_SMOOTHER_NO_CLASS while undecided   */
    int16_t committed_class;   /* GESTURE_SMOOTHER_NO_CLASS unless a new word */
} gesture_smoother_result_t;

void gesture_smoother_init(gesture_smoother_t *smoother, uint8_t window_size, uint8_t min_votes,
                           uint16_t min_confidence_permille, int16_t none_class);

void gesture_smoother_reset(gesture_smoother_t *smoother);

gesture_smoother_result_t gesture_smoother_update(gesture_smoother_t *smoother,
                                                  int16_t class_index,
                                                  uint16_t confidence_permille);

#ifdef __cplusplus
}
#endif

#endif /* GESTURE_SMOOTHER_H */
