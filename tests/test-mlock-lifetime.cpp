// Keep the allocation mapped so munmap cannot hide a missing unlock.
#include "llama-mmap.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>

static long locked_kib() {
    FILE * status = fopen("/proc/self/status", "r");
    if (!status) {
        return -1;
    }
    long result = -1;
    char line[256];
    while (fgets(line, sizeof(line), status)) {
        if (sscanf(line, "VmLck: %ld kB", &result) == 1) {
            break;
        }
    }
    fclose(status);
    return result;
}

int main() {
    const long page = sysconf(_SC_PAGESIZE);
    const long before = locked_kib();
    if (page <= 0 || before < 0) {
        fprintf(stderr, "Skipping: cannot read page size or VmLck\n");
        return 77;
    }

    void * ptr = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    if (mlock(ptr, page) != 0) {
        perror("Skipping: cannot lock one page");
        munmap(ptr, page);
        return 77;
    }
    // Sanitizers can intercept mlock and return success without locking pages.
    const long control = locked_kib();
    if (munlock(ptr, page) != 0) {
        perror("munlock");
        munmap(ptr, page);
        return 1;
    }

    if (control != before + page / 1024) {
        fprintf(stderr, "Skipping: direct mlock did not increase VmLck by one page\n");
        munmap(ptr, page);
        return 77;
    }

    int result = 0;
    for (bool fail_growth : { false, true }) {
        long live;
        {
            llama_mlock lock;
            lock.init(static_cast<char *>(ptr) + 1);
            lock.grow_to(page - 1);
            live = locked_kib();
            if (fail_growth) {
                lock.grow_to(SIZE_MAX);
                if (locked_kib() != before) {
                    fprintf(stderr, "Failed growth did not release the initial lock\n");
                    result = 1;
                }
            }
        }
        const long after = locked_kib();
        if (live != control || after != before) {
            fprintf(stderr, "fail_growth=%d: VmLck before=%ld live=%ld after=%ld KiB\n", fail_growth, before, live, after);
            result = 1;
        }
    }
    munmap(ptr, page);
    return result;
}
