/* SwiftBlood Chat native launcher (Windows .exe / Linux ELF).
 * Embeds the Blood-policy zipapp, extracts to temp, runs Python 3.
 * Chat-only. Generation fail-closed in the app itself. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <process.h>
#else
#include <unistd.h>
#include <sys/wait.h>
#endif
#include "payload.h"

static int write_payload(char *path, size_t cap) {
#ifdef _WIN32
    char dir[MAX_PATH];
    if (!GetTempPathA(sizeof dir, dir)) return 0;
    snprintf(path, cap, "%sswiftblood-chat-%lu.pyz", dir,
             (unsigned long)GetCurrentProcessId());
#else
    snprintf(path, cap, "/tmp/swiftblood-chat-%ld.pyz", (long)getpid());
#endif
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    size_t w = fwrite(payload, 1, payload_len, f);
    fclose(f);
    return w == payload_len;
}

int main(int argc, char **argv) {
    char path[1024];
    if (!write_payload(path, sizeof path)) {
        fprintf(stderr, "swiftblood-chat: cannot extract payload\n");
        return 1;
    }
    const char *pys[] = {
#ifdef _WIN32
        "py", "python", "python3",
#else
        "python3", "python",
#endif
        NULL};
    for (int i = 0; pys[i]; i++) {
        char **args = malloc(sizeof(char *) * (argc + 3));
        args[0] = (char *)pys[i];
#ifdef _WIN32
        int off = 1;
        if (strcmp(pys[i], "py") == 0) args[off++] = "-3";
        args[off++] = path;
        for (int j = 1; j < argc; j++) args[off++] = argv[j];
        args[off] = NULL;
        int rc = (int)_spawnvp(_P_WAIT, pys[i], (const char *const *)args);
        free(args);
        if (rc != -1) { remove(path); return rc; }
#else
        args[1] = path;
        for (int j = 1; j < argc; j++) args[j + 1] = argv[j];
        args[argc + 1] = NULL;
        pid_t pid = fork();
        if (pid == 0) { execvp(pys[i], args); _exit(127); }
        int st = 0; waitpid(pid, &st, 0);
        free(args);
        if (WIFEXITED(st) && WEXITSTATUS(st) != 127) {
            remove(path); return WEXITSTATUS(st);
        }
#endif
    }
    remove(path);
    fprintf(stderr, "swiftblood-chat: Python 3 not found. Install Python 3.10+ "
                    "from python.org, then re-run.\n");
    return 1;
}
