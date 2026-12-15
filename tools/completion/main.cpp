#include "log.h"

int llama_completion(int argc, char ** argv);

int main(int argc, char ** argv) {
    const int result = llama_completion(argc, argv);
    // Generated tokens are queued on the log worker. Drain it before process exit.
    common_log_pause(common_log_main());
    return result;
}
