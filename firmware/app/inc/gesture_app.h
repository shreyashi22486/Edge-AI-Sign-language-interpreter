/**
 * @file    gesture_app.h
 * @brief   Gesture Translator application: receives frames, pre-processes them,
 *          runs the CNN, smooths predictions and reports translated words.
 */
#ifndef GESTURE_APP_H
#define GESTURE_APP_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Initialises the classifier and smoother. Returns false on a fatal error. */
bool gesture_app_init(const char *clock_source_name);

/** One iteration of the main loop (non-blocking apart from packet reception). */
void gesture_app_poll(void);

#ifdef __cplusplus
}
#endif

#endif /* GESTURE_APP_H */
