/**
 * firmware_inference_sim.cc - runs the firmware's classifier code on a PC.
 *
 * stdin : N grayscale images, each input_width*input_height raw uint8 bytes
 * stdout: first line  "INFO <w> <h> <classes> <arena_used_bytes>"
 *         then one line per image: "<class_index> <confidence_permille>"
 *
 * Uses the same gesture_classifier.cc, the same lookup-table quantisation and
 * the same model data as the STM32 build (TFLM reference kernels instead of
 * CMSIS-NN, which are bit-exact for int8).
 */
#include <cstdio>
#include <vector>

#include "gesture_classifier.h"
#include "image_preprocessing.h"

int main()
{
    const gesture_classifier_status_t status = gesture_classifier_init();
    if (status != GESTURE_CLASSIFIER_OK)
    {
        std::fprintf(stderr, "init failed: %s\n", gesture_classifier_status_string(status));
        return 1;
    }

    const gesture_model_info_t *info = gesture_classifier_info();
    const size_t pixels = (size_t)info->input_width * info->input_height;
    std::printf("INFO %u %u %u %zu\n", info->input_width, info->input_height, info->num_classes,
                info->arena_used_bytes);

    int8_t lut[256];
    image_build_int8_lut(info->input_scale, info->input_zero_point, lut);

    std::vector<uint8_t> image(pixels);
    while (std::fread(image.data(), 1, pixels, stdin) == pixels)
    {
        image_quantize_int8(image.data(), pixels, lut, gesture_classifier_input());
        gesture_prediction_t prediction;
        if (gesture_classifier_run(&prediction) != GESTURE_CLASSIFIER_OK)
        {
            std::fprintf(stderr, "invoke failed\n");
            return 2;
        }
        std::printf("%d %u\n", prediction.class_index, prediction.confidence_permille);
    }
    return 0;
}
