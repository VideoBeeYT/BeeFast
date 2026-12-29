// BeeFast PLE page-cache keeper.
// Maps the PLE shard read-only, warms every page sequentially (parallel slices), mlock()s the mapping so the
// 10.7 GiB per-layer-embedding table stays in host RAM across engine restarts, and reports status as JSON.
// Build: gcc -O2 -Wall -Wextra -pthread -o bin/ple-keeper ple_keeper.c
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int sig) { (void)sig; g_stop = 1; }

static double mono_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
  const uint8_t *base;
  uint64_t begin;
  uint64_t end;
  uint64_t page;
  uint64_t sink;
} WarmArg;

static void *warm_worker(void *vp) {
  WarmArg *a = (WarmArg *)vp;
  uint64_t acc = 0;
  for (uint64_t off = a->begin; off < a->end; off += a->page) acc += a->base[off];
  a->sink = acc;
  return NULL;
}

static uint64_t resident_bytes(const uint8_t *m, uint64_t size, uint64_t page) {
  const uint64_t pages = (size + page - 1) / page;
  unsigned char *vec = (unsigned char *)malloc((size_t)pages);
  if (!vec) return 0;
  if (mincore((void *)m, (size_t)size, vec) != 0) {
    free(vec);
    return 0;
  }
  uint64_t res = 0;
  for (uint64_t i = 0; i < pages; ++i)
    if (vec[i] & 1u) ++res;
  free(vec);
  return res * page;
}

static int write_status(const char *path, const char *ple_path, uint64_t size, uint64_t res,
                        int locked, double warm_s, double lock_s) {
  if (!path || !*path) return 0;
  char tmp[1024];
  snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());
  FILE *f = fopen(tmp, "w");
  if (!f) return -1;
  fprintf(f,
          "{\"pid\":%d,\"path\":\"%s\",\"size_bytes\":%llu,\"resident_bytes\":%llu,"
          "\"resident_pct\":%.2f,\"locked\":%s,\"warm_seconds\":%.3f,\"lock_seconds\":%.3f,\"ts\":%.3f}\n",
          (int)getpid(), ple_path, (unsigned long long)size, (unsigned long long)res,
          size ? 100.0 * (double)res / (double)size : 0.0, locked ? "true" : "false", warm_s, lock_s,
          (double)time(NULL));
  if (fclose(f) != 0) {
    unlink(tmp);
    return -1;
  }
  if (rename(tmp, path) != 0) {
    unlink(tmp);
    return -1;
  }
  return 0;
}

static void usage(void) {
  fprintf(stderr,
          "usage: ple-keeper [--path SHARD2.gguf] [--status-file FILE] [--threads N] [--once] [--check]\n"
          "                   [--no-mlock] [--min-size BYTES]\n");
}

int main(int argc, char **argv) {
  const char *path = "Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00002-of-00002.gguf";
  const char *status_file = NULL;
  int threads = 8;
  int once = 0, check = 0, no_mlock = 0;
  uint64_t min_size = 10ull << 30;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--path") == 0 && i + 1 < argc) path = argv[++i];
    else if (strcmp(argv[i], "--status-file") == 0 && i + 1 < argc) status_file = argv[++i];
    else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
    else if (strcmp(argv[i], "--once") == 0) once = 1;
    else if (strcmp(argv[i], "--check") == 0) check = 1;
    else if (strcmp(argv[i], "--no-mlock") == 0) no_mlock = 1;
    else if (strcmp(argv[i], "--min-size") == 0 && i + 1 < argc) min_size = strtoull(argv[++i], NULL, 10);
    else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage(); return 0; }
    else { fprintf(stderr, "ple-keeper: unknown argument %s\n", argv[i]); usage(); return 2; }
  }
  if (threads < 1) threads = 1;
  if (threads > 32) threads = 32;
  const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) { fprintf(stderr, "ple-keeper: open %s: %s\n", path, strerror(errno)); return 1; }
  struct stat st;
  if (fstat(fd, &st) != 0) { fprintf(stderr, "ple-keeper: stat %s: %s\n", path, strerror(errno)); close(fd); return 1; }
  const uint64_t size = (uint64_t)st.st_size;
  if (size < min_size) {
    fprintf(stderr, "ple-keeper: %s is only %llu bytes (< %llu): shard not complete?\n", path,
            (unsigned long long)size, (unsigned long long)min_size);
    close(fd);
    return 1;
  }
  unsigned char magic[4] = {0};
  if (pread(fd, magic, 4, 0) != 4 || memcmp(magic, "GGUF", 4) != 0) {
    fprintf(stderr, "ple-keeper: %s is not a GGUF file\n", path);
    close(fd);
    return 1;
  }
  uint8_t *m = (uint8_t *)mmap(NULL, (size_t)size, PROT_READ, MAP_SHARED, fd, 0);
  if (m == MAP_FAILED) {
    fprintf(stderr, "ple-keeper: mmap %s: %s\n", path, strerror(errno));
    close(fd);
    return 1;
  }
  const uint64_t res0 = resident_bytes(m, size, page);
  if (check) {
    printf("{\"path\":\"%s\",\"size_bytes\":%llu,\"resident_bytes\":%llu,\"resident_pct\":%.2f}\n", path,
           (unsigned long long)size, (unsigned long long)res0,
           size ? 100.0 * (double)res0 / (double)size : 0.0);
    munmap(m, (size_t)size);
    close(fd);
    return 0;
  }
  double warm_s = 0.0;
  if (res0 >= (size * 99) / 100) {
    fprintf(stderr, "ple-keeper: already %.1f%% resident; no warm needed\n", 100.0 * (double)res0 / (double)size);
  } else {
    const double t0 = mono_s();
    pthread_t th[32];
    WarmArg args[32];
    const int nth = threads;
    for (int t = 0; t < nth; ++t) {
      args[t].base = m;
      args[t].page = page;
      args[t].begin = ((size * (uint64_t)t) / (uint64_t)nth) & ~(page - 1);
      args[t].end = (t + 1 == nth) ? size : (((size * (uint64_t)(t + 1)) / (uint64_t)nth) & ~(page - 1));
      args[t].sink = 0;
      if (pthread_create(&th[t], NULL, warm_worker, &args[t]) != 0) {
        // fallback inline for this slice
        args[t].begin = args[t].begin;
        warm_worker(&args[t]);
        th[t] = 0;
      }
    }
    for (int t = 0; t < nth; ++t)
      if (th[t]) pthread_join(th[t], NULL);
    warm_s = mono_s() - t0;
    const uint64_t res1 = resident_bytes(m, size, page);
    fprintf(stderr, "ple-keeper: warmed %llu bytes in %.2f s (resident %.1f%%)\n",
            (unsigned long long)size, warm_s, 100.0 * (double)res1 / (double)size);
  }
  double lock_s = 0.0;
  int locked = 0;
  if (!no_mlock) {
    const double t0 = mono_s();
    if (mlock(m, (size_t)size) != 0) {
      fprintf(stderr, "ple-keeper: mlock(%llu bytes) failed: %s (need LimitMEMLOCK >= %llu)\n",
              (unsigned long long)size, strerror(errno), (unsigned long long)(size + (64ull << 20)));
      write_status(status_file, path, size, resident_bytes(m, size, page), 0, warm_s, mono_s() - t0);
      munmap(m, (size_t)size);
      close(fd);
      return 3;
    }
    lock_s = mono_s() - t0;
    locked = 1;
  }
  const uint64_t res2 = resident_bytes(m, size, page);
  fprintf(stderr, "ple-keeper: %s %llu bytes, resident %.2f%% (mlock %s, %.3f s)\n",
          locked ? "locked" : "mapped", (unsigned long long)size, 100.0 * (double)res2 / (double)size,
          locked ? "ok" : "off", lock_s);
  write_status(status_file, path, size, res2, locked, warm_s, lock_s);
  if (once) {
    if (locked) munlock(m, (size_t)size);
    munmap(m, (size_t)size);
    close(fd);
    return 0;
  }
  signal(SIGTERM, on_sig);
  signal(SIGINT, on_sig);
  while (!g_stop) {
    struct timespec req = {1, 0};
    nanosleep(&req, NULL);
  }
  if (locked) munlock(m, (size_t)size);
  munmap(m, (size_t)size);
  close(fd);
  return 0;
}
