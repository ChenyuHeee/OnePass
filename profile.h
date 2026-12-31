#ifndef A7_PROFILE_H
#define A7_PROFILE_H
#include <stdio.h>
#include <string.h>

/* No sampling thread on the single-core board. Record system counters at
   phase boundaries in the same log as the runner's own timings. */
#ifdef __linux__
static void a7_counters(const char *path, const char *wanted)
{
    FILE *file = fopen(path, "r");
    if (!file)
        return;
    char line[192];
    while (fgets(line, sizeof(line), file)) {
        size_t n = strcspn(line, ": \t");
        if (n == 0 || n > 48 || !line[n])
            continue;
        char key[52];
        snprintf(key, sizeof(key), " %.*s ", (int)n, line);
        if (!strstr(wanted, key))
            continue;
        line[n] = 0;
        char *first = line + n + 1;
        first += strspn(first, " \t");
        first[strspn(first, "0123456789")] = 0;
        fprintf(stderr, " %s=%s", line, first);
    }
    fclose(file);
}
#endif

static void a7_snapshot(const char *phase, unsigned pos)
{
#ifdef __linux__
    fprintf(stderr, "snapshot phase=%s pos=%u", phase, pos);
    a7_counters("/proc/meminfo", " MemAvailable MemFree Cached AnonPages SwapFree Dirty ");
    a7_counters("/proc/self/status", " VmRSS VmHWM VmSwap RssAnon RssFile VmPTE ");
    a7_counters("/proc/vmstat", " pswpin pswpout pgmajfault pgscan_direct pgscan_kswapd "
                "pgsteal_direct pgsteal_kswapd workingset_refault_file oom_kill ");
    FILE *file = fopen("/sys/block/mmcblk0/stat", "r");
    if (file) {
        unsigned long long reads, merged, sectors, millis, writes, wmerged, wsectors;
        if (fscanf(file, "%llu%llu%llu%llu%llu%llu%llu", &reads, &merged, &sectors, &millis,
                   &writes, &wmerged, &wsectors) == 7)
            fprintf(stderr, " mmc_reads=%llu mmc_sectors=%llu mmc_written=%llu",
                    reads, sectors, wsectors);
        fclose(file);
    }
    file = fopen("/sys/block/zram0/mm_stat", "r");
    if (file) {
        unsigned long original, compressed, used;
        if (fscanf(file, "%lu%lu%lu", &original, &compressed, &used) == 3)
            fprintf(stderr, " zram_orig=%lu zram_compr=%lu zram_used=%lu", original, compressed, used);
        fclose(file);
    }
    fputc('\n', stderr);
#else
    (void)phase;
    (void)pos;
#endif
}
#endif
