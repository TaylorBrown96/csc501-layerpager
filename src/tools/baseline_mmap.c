// baseline_mmap.c - Baseline 1 (#7): one cold-cache run of stock llama.cpp
// with default mmap loading, under a cgroup v2 memory cap.
//
// Usage: build/baseline_mmap <limit>
//   <limit> is passed straight to scripts/bench/run_limited.sh:
//   a percent of the model file (50%), an IEC size (1G), or bytes.
//
// Steps (run from the repo root, whatever directory you start in):
//   1. sudo -v, so a password prompt (if any) shows on the terminal
//   2. scripts/bench/drop_caches.sh                       (cold cache)
//   3. scripts/bench/run_limited.sh <limit> llama-completion <fixed args>
// Steps 2 and 3 write to results/raw/mmap_<limit>_<timestamp>.log, after a
// header with the date, kernel, llama.cpp commit, model and exact command.
// llama-completion runs with build/libtoken_timer.so preloaded (#9), which
// writes one row per forward pass to results/raw/mmap_<limit>_<timestamp>.tokens.csv.
// At the end it prints the timing lines, the run_limited summary and the
// per-token stats (scripts/analysis/token_stats.py).
//
// Exit code: run_limited.sh's, which is llama-completion's (137 = OOM-killed).
//
// The bash scripts do all the cgroup and sudo work. This program only runs
// them (fork + execvp + waitpid) with output redirected to the log (dup2).

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

// ---- The recorded command for baseline 1 (see docs/experiment-plan.md) ----
// Do NOT add --load-mode none/mlock/mmap+mlock/dio: they turn off plain mmap.
// (This llama.cpp version replaced --no-mmap / --mlock with --load-mode.)
#define LLAMA "third_party/llama.cpp/build/bin/llama-completion"
#define MODEL "models/qwen2.5-3b-instruct-q4_k_m.gguf"

static const char *const llama_args[] = {
    LLAMA,
    "-m", MODEL,
    "-p", "The operating system kernel is responsible for",
    "-n", "32", "--ignore-eos",  // always exactly 32 generated tokens
    "-t", "4",                   // 4 vCPU
    "-s", "42",                  // fixed seed: same output every run
    "-c", "512",                 // small KV cache (default 32k is ~1.2 GB)
    "-no-cnv",                   // one-shot, no chat mode
    "--no-repack",               // keep weights in the mmap (see #4)
    "--load-mode", "mmap",       // plain mmap, stated explicitly
    NULL,
};
#define N_LLAMA_ARGS (sizeof(llama_args) / sizeof(llama_args[0]) - 1)

#define DROP_CACHES "scripts/bench/drop_caches.sh"
#define RUN_LIMITED "scripts/bench/run_limited.sh"
#define RAW_DIR "results/raw"
#define TOKEN_TIMER "build/libtoken_timer.so"   // per-token latency (#9)
#define TOKEN_STATS "scripts/analysis/token_stats.py"

// Run argv as a child process and wait for it. If out_fd >= 0, the child's
// stdout and stderr go there. Returns the exit code, 128+signal if it was
// killed, or -1 if it could not be started.
static int run(const char *const argv[], int out_fd)
{
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return -1;
    }
    if (pid == 0) {
        signal(SIGINT, SIG_DFL);  // the parent ignores Ctrl-C; the child must not
        if (out_fd >= 0) {
            if (dup2(out_fd, STDOUT_FILENO) < 0 || dup2(out_fd, STDERR_FILENO) < 0) {
                perror("dup2");
                _exit(127);
            }
            close(out_fd);
        }
        execvp(argv[0], (char *const *)argv);
        perror(argv[0]);  // only reached if exec failed
        _exit(127);
    }

    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            perror("waitpid");
            return -1;
        }
    }
    if (WIFEXITED(status))
        return WEXITSTATUS(status);
    if (WIFSIGNALED(status))
        return 128 + WTERMSIG(status);
    return -1;
}

// cd to the repo root: this binary lives in <root>/build/.
static int chdir_repo_root(void)
{
    char path[4096];
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (n < 0) {
        perror("readlink /proc/self/exe");
        return -1;
    }
    path[n] = '\0';
    for (int i = 0; i < 2; i++) {  // strip "/baseline_mmap", then "/build"
        char *slash = strrchr(path, '/');
        if (!slash)
            return -1;
        *slash = '\0';
    }
    if (chdir(path) < 0) {
        perror(path);
        return -1;
    }
    return 0;
}

// Short llama.cpp commit hash, or "unknown".
static void llama_commit(char *buf, size_t len)
{
    snprintf(buf, len, "unknown");
    FILE *p = popen("git -C third_party/llama.cpp rev-parse --short HEAD 2>/dev/null", "r");
    if (!p)
        return;
    if (fgets(buf, (int)len, p))
        buf[strcspn(buf, "\n")] = '\0';
    else
        snprintf(buf, len, "unknown");
    pclose(p);
}

// Write one argument so the "# cmd:" line can be copied and rerun.
static void write_arg(int fd, const char *arg)
{
    if (strpbrk(arg, " \t\"$*?&;|<>()"))
        dprintf(fd, " '%s'", arg);  // none of our args contain a single quote
    else
        dprintf(fd, " %s", arg);
}

// Print the interesting lines of the log: llama.cpp timings, faults and
// bytes read from time -v, and the whole run_limited summary block.
static void print_summary(const char *log_path)
{
    FILE *f = fopen(log_path, "r");
    if (!f) {
        perror(log_path);
        return;
    }
    char *line = NULL;
    size_t cap = 0;
    int in_summary = 0;
    while (getline(&line, &cap, f) > 0) {
        if (strncmp(line, "=== run_limited ===", 19) == 0)
            in_summary = 1;
        if (in_summary ||
            strstr(line, "prompt eval time =") ||
            strstr(line, "       eval time =") ||
            strstr(line, "Major (requiring I/O) page faults") ||
            strstr(line, "File system inputs"))
            fputs(line, stdout);
    }
    free(line);
    fclose(f);
}

int main(int argc, char *argv[])
{
    if (argc != 2 || argv[1][0] == '-') {
        fprintf(stderr,
                "usage: %s <limit>\n"
                "  <limit>: percent of the model (50%%), size (1G), or bytes\n"
                "  One cold-cache run of plain-mmap llama.cpp under the cap.\n",
                argv[0]);
        return 2;
    }
    const char *limit = argv[1];

    if (chdir_repo_root() < 0)
        return 1;
    if (access(TOKEN_TIMER, R_OK) < 0) {
        fprintf(stderr, "missing %s (run make)\n", TOKEN_TIMER);
        return 1;
    }
    if (access(LLAMA, X_OK) < 0) {
        fprintf(stderr, "missing %s (run scripts/env/build_llama.sh)\n", LLAMA);
        return 1;
    }
    struct stat model_st;
    if (stat(MODEL, &model_st) < 0) {
        fprintf(stderr, "missing %s (run scripts/env/get_model.sh)\n", MODEL);
        return 1;
    }

    // Log name: results/raw/mmap_50pct_20261114-153000.log
    char label[64];
    size_t j = 0;
    for (const char *c = limit; *c && j < sizeof(label) - 4; c++) {
        if (*c == '%') {
            memcpy(label + j, "pct", 3);
            j += 3;
        } else if (*c == '/') {
            label[j++] = '_';
        } else {
            label[j++] = *c;
        }
    }
    label[j] = '\0';

    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    char stamp[32], iso[40];
    strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tm);
    strftime(iso, sizeof(iso), "%Y-%m-%dT%H:%M:%S%z", &tm);

    char log_path[256];
    snprintf(log_path, sizeof(log_path), RAW_DIR "/mmap_%s_%s.log", label, stamp);
    mkdir(RAW_DIR, 0755);  // usually exists already

    // Per-token CSV next to the log. LD_PRELOAD and TT_CSV get absolute
    // paths so they don't depend on the directory run_limited.sh runs in.
    char root[3072], tt_preload[3200], tt_csv[3400], csv_path[256];
    if (!getcwd(root, sizeof(root))) {
        perror("getcwd");
        return 1;
    }
    snprintf(csv_path, sizeof(csv_path), RAW_DIR "/mmap_%s_%s.tokens.csv", label, stamp);
    snprintf(tt_preload, sizeof(tt_preload), "LD_PRELOAD=%s/" TOKEN_TIMER, root);
    snprintf(tt_csv, sizeof(tt_csv), "TT_CSV=%s/%s", root, csv_path);
    int log_fd = open(log_path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (log_fd < 0) {
        perror(log_path);
        return 1;
    }

    // Full command: run_limited.sh <limit> env LD_PRELOAD=<timer> TT_CSV=<csv> llama-completion <args...>
    const char *cmd[N_LLAMA_ARGS + 6];
    size_t c = 0;
    cmd[c++] = RUN_LIMITED;
    cmd[c++] = limit;
    cmd[c++] = "env";
    cmd[c++] = tt_preload;
    cmd[c++] = tt_csv;
    for (size_t i = 0; i < N_LLAMA_ARGS; i++)
        cmd[c++] = llama_args[i];
    cmd[c] = NULL;

    // Header
    struct utsname u;
    uname(&u);
    char commit[64];
    llama_commit(commit, sizeof(commit));
    dprintf(log_fd, "# baseline 1: plain mmap (#7)\n");
    dprintf(log_fd, "# date: %s  kernel: %s  llama.cpp: %s\n", iso, u.release, commit);
    dprintf(log_fd, "# model: %s  size: %lld  limit: %s\n", MODEL,
            (long long)model_st.st_size, limit);
    dprintf(log_fd, "# cmd:");
    for (size_t i = 0; cmd[i]; i++)
        write_arg(log_fd, cmd[i]);
    dprintf(log_fd, "\n");

    // Ctrl-C reaches the children directly (same process group), and
    // run_limited.sh removes its cgroup. We just wait and report.
    signal(SIGINT, SIG_IGN);

    const char *sudo_v[] = {"sudo", "-v", NULL};
    if (run(sudo_v, -1) != 0) {
        fprintf(stderr, "sudo failed\n");
        return 1;
    }

    printf("log: %s\ntokens: %s\n", log_path, csv_path);
    fflush(stdout);

    const char *drop[] = {DROP_CACHES, NULL};
    int rc = run(drop, log_fd);
    if (rc != 0) {
        fprintf(stderr, "%s failed (exit %d), see %s\n", DROP_CACHES, rc, log_path);
        close(log_fd);
        return 1;
    }

    printf("running under limit %s ...\n", limit);
    fflush(stdout);
    rc = run(cmd, log_fd);
    close(log_fd);

    print_summary(log_path);
    if (access(csv_path, R_OK) == 0) {
        fflush(stdout);
        const char *stats[] = {TOKEN_STATS, csv_path, NULL};
        run(stats, -1);
    }
    if (rc != 0)
        fprintf(stderr, "run failed: exit %d%s\n", rc,
                rc == 137 ? " (OOM-killed: run is invalid)" : "");
    return rc < 0 ? 1 : rc;
}
