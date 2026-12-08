/**
 * @file    gesture_smoother.c
 * @brief   Majority-vote temporal filter + word commit logic (hardware independent).
 */
#include "gesture_smoother.h"

void gesture_smoother_init(gesture_smoother_t *smoother, uint8_t window_size, uint8_t min_votes,
                           uint16_t min_confidence_permille, int16_t none_class)
{
    if (window_size == 0U)
    {
        window_size = 1U;
    }
    if (window_size > GESTURE_SMOOTHER_MAX_WINDOW)
    {
        window_size = GESTURE_SMOOTHER_MAX_WINDOW;
    }
    if (min_votes == 0U || min_votes > window_size)
    {
        min_votes = window_size;
    }

    smoother->window_size             = window_size;
    smoother->min_votes               = min_votes;
    smoother->min_confidence_permille = min_confidence_permille;
    smoother->none_class              = none_class;
    gesture_smoother_reset(smoother);
}

void gesture_smoother_reset(gesture_smoother_t *smoother)
{
    for (uint32_t i = 0; i < GESTURE_SMOOTHER_MAX_WINDOW; ++i)
    {
        smoother->history[i] = GESTURE_SMOOTHER_NO_CLASS;
    }
    smoother->next_slot     = 0U;
    smoother->filled        = 0U;
    smoother->latched_class = smoother->none_class;
}

gesture_smoother_result_t gesture_smoother_update(gesture_smoother_t *smoother,
                                                  int16_t class_index,
                                                  uint16_t confidence_permille)
{
    gesture_smoother_result_t result = { GESTURE_SMOOTHER_NO_CLASS, GESTURE_SMOOTHER_NO_CLASS };

    const int16_t vote = (class_index >= 0 && class_index < GESTURE_SMOOTHER_MAX_CLASSES &&
                          confidence_permille >= smoother->min_confidence_permille)
                             ? class_index
                             : GESTURE_SMOOTHER_NO_CLASS;

    smoother->history[smoother->next_slot] = vote;
    smoother->next_slot = (uint8_t)((smoother->next_slot + 1U) % smoother->window_size);
    if (smoother->filled < smoother->window_size)
    {
        smoother->filled++;
    }

    uint8_t votes[GESTURE_SMOOTHER_MAX_CLASSES] = {0};
    for (uint32_t i = 0; i < smoother->filled; ++i)
    {
        if (smoother->history[i] != GESTURE_SMOOTHER_NO_CLASS)
        {
            votes[smoother->history[i]]++;
        }
    }

    /* Lowest class index wins ties (deterministic, mirrored in Python). */
    int16_t best_class = GESTURE_SMOOTHER_NO_CLASS;
    uint8_t best_votes = 0U;
    for (int16_t c = 0; c < GESTURE_SMOOTHER_MAX_CLASSES; ++c)
    {
        if (votes[c] > best_votes)
        {
            best_votes = votes[c];
            best_class = c;
        }
    }

    if (best_votes >= smoother->min_votes)
    {
        result.stable_class = best_class;
        if (best_class != smoother->latched_class)
        {
            smoother->latched_class = best_class;
            if (best_class != smoother->none_class)
            {
                result.committed_class = best_class;
            }
        }
    }
    return result;
}
