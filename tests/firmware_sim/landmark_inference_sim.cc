/**
 * landmark_inference_sim.cc - runs the firmware's landmark_classifier.cc on a PC.
 *
 *   landmark_inference_sim one|two     stdin: N x (inputs float32)   -> "<model index> <permille>"
 *   landmark_inference_sim decide      stdin: N x (uint8 has_two, 42 float32 [, 87 float32])
 *                                                                    -> "<class> <permille> <model>"
 * First stdout line: "INFO <one arena used> <two arena used> <tag>"
 */
#include <cstdio>
#include <cstring>
#include <vector>

#include "landmark_classifier.h"

int main(int argc, char **argv)
{
    const char *mode = (argc > 1) ? argv[1] : "decide";
    const landmark_classifier_status_t status = landmark_classifier_init();
    if (status != LANDMARK_CLASSIFIER_OK)
    {
        std::fprintf(stderr, "init failed: %s\n", landmark_classifier_status_string(status));
        return 1;
    }
    std::printf("INFO %zu %zu %s\n", landmark_classifier_info(LANDMARK_MODEL_ONE_HAND)->arena_used_bytes,
                landmark_classifier_info(LANDMARK_MODEL_TWO_HAND)->arena_used_bytes, g_landmark_model_tag);
    std::fflush(stdout);

    std::vector<float> one(LANDMARK_ONE_HAND_INPUTS), two(LANDMARK_TWO_HAND_INPUTS);
    landmark_decision_t d;

    if (std::strcmp(mode, "decide") != 0)
    {
        const bool is_two = std::strcmp(mode, "two") == 0;
        std::vector<float> &x = is_two ? two : one;
        while (std::fread(x.data(), sizeof(float), x.size(), stdin) == x.size())
        {
            if (landmark_classifier_run(is_two ? LANDMARK_MODEL_TWO_HAND : LANDMARK_MODEL_ONE_HAND, x.data(), &d) !=
                LANDMARK_CLASSIFIER_OK)
            {
                return 2;
            }
            std::printf("%d %u\n", d.class_index, d.confidence_permille);
        }
        return 0;
    }

    unsigned char has_two;
    while (std::fread(&has_two, 1, 1, stdin) == 1)
    {
        if (std::fread(one.data(), sizeof(float), one.size(), stdin) != one.size()) return 3;
        if (has_two && std::fread(two.data(), sizeof(float), two.size(), stdin) != two.size()) return 3;
        if (landmark_classifier_decide(one.data(), has_two ? two.data() : nullptr, &d) != LANDMARK_CLASSIFIER_OK)
        {
            return 2;
        }
        std::printf("%d %u %d\n", d.class_index, d.confidence_permille, (int)d.model);
        std::fflush(stdout);                 /* used interactively by tests/fake_board.py */
    }
    return 0;
}
