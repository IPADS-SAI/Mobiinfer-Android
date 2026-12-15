// Delayed restoration, interrupted high-water intervals and allocation failure.
#include "test-moe-pressure-helpers.h"

using namespace pressure_test;

int main(int argc, char ** argv) {
    return run_slab_test(argc, argv, 300, [](const Slab & slab) {
        // The 300 ms restore delay starts after the 500 ms release cooldown.
        for (auto t : { 1001, 1499, 1500, 1799 }) {
            slab.step(t, 4000, Effect::hold);
        }
        slab.step(1800, 4000, Effect::restore);
        slab.step(2299, 999, Effect::hold);
        slab.step(2300, 999, Effect::release);

        // Crossing into the hysteresis band interrupts the high-water interval.
        for (auto t : { 2400, 2799, 2800, 2899 }) {
            slab.step(t, 4000, Effect::hold);
        }
        slab.step(2900, 1500, Effect::hold);
        slab.step(3100, 4000, Effect::hold);
        slab.step(3101, 4000, Effect::hold);
        slab.step(3200, 999, Effect::release);
        for (auto t : { 3300, 3699, 3700, 3999 }) {
            slab.step(t, 4000, Effect::hold);
        }
        slab.step(4000, 4000, Effect::restore);
        slab.step(4499, 999, Effect::hold);
        slab.step(4500, 999, Effect::release);

        // Failed restoration preserves the window and permits immediate retry.
        for (auto t : { 4600, 5000, 5299 }) {
            slab.step(t, 4000, Effect::hold);
        }
        set_env("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1");
        slab.step(5300, 4000, Effect::hold);
        unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
        slab.step(5301, 4000, Effect::restore);
    });
}
