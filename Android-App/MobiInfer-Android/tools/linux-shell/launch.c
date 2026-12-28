// Android Process.destroy() sends SIGTERM. PRoot ignores SIGTERM, so keep a
// waitable parent with the normal signal disposition for each invocation.
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

static int follow_parent(pid_t parent) {
    // Also cover death between fork and prctl. The signal is cleared by fork.
    return prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0) == 0 && getppid() == parent;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        return 125;
    }
    char * end = NULL;
    const long parent = strtol(argv[1], &end, 10);
    if (parent <= 1 || *end != '\0' || !follow_parent(parent) || signal(SIGTERM, SIG_DFL) == SIG_ERR) {
        return 125;
    }

    const pid_t supervisor = getpid();
    const pid_t tracer = fork();
    if (tracer < 0) {
        return 125;
    }
    if (tracer == 0) {
        // On cancellation or app death the kernel kills PRoot. Its EXITKILL
        // trace option also terminates the shell and any traced descendants.
        if (!follow_parent(supervisor)) {
            _exit(125);
        }
        execv(argv[2], argv + 2);
        perror("Linux shell launcher");
        _exit(126);
    }

    int status;
    while (waitpid(tracer, &status, 0) < 0) {
        if (errno != EINTR) {
            return 125;
        }
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
