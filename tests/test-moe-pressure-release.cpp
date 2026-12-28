// Release and cooldown on a non-paging window with immediate restoration.
#include "test-moe-pressure-helpers.h"

using namespace pressure_test;

int main(int argc, char ** argv) {
    return run_slab_test(argc, argv, 0, [](const Slab & slab) {
        // The first release was at t=1000. Cooldown expires at exactly 1500.
        slab.step(1001, 999, Effect::hold);
        slab.step(1499, 999, Effect::hold);
        slab.step(1500, 999, Effect::release);
        slab.step(1501, 999, Effect::hold);

        // The fixture keeps its last full group even under sustained pressure.
        slab.step(2000, 999, Effect::hold);
        slab.step(2001, 999, Effect::hold);
        slab.step(2500, 4000, Effect::restore);

        // A restore restarts cooldown. End with the reduced window in use.
        slab.step(2999, 999, Effect::hold);
        slab.step(3000, 999, Effect::release);
    });
}
