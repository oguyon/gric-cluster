/**
 * @file status_shm.c
 * @brief Process status and CPU telemetry functions for gric-status.
 */

#include "status_internal.h"
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libproc.h>
#include <mach/mach_time.h>
#endif

/**
 * is_pid_alive() - Checks if a process ID is currently running.
 * @pid: The process ID to query.
 *
 * Sends signal 0 to the target process. Returns 1 if alive/accessible,
 * or 0 if it has definitely exited.
 *
 * Return: 1 if the process is alive, 0 otherwise.
 */
int is_pid_alive(
    pid_t pid)
{
    if (pid <= 0)
    {
        return 0;
    }

    if (kill(pid, 0) == 0)
    {
        return 1;
    }

    if (errno == ESRCH)
    {
        return 0;
    }

    return 1;
}

/**
 * get_process_cpu_ticks() - Read process user and system CPU ticks.
 * @pid:   The process ID to query.
 * @utime: Output pointer for user-mode CPU ticks.
 * @stime: Output pointer for system-mode CPU ticks.
 *
 * Parses /proc/<pid>/stat on Linux or proc_pidinfo() on macOS.
 *
 * Return: 0 on success, -1 on failure.
 */
int get_process_cpu_ticks(
    pid_t          pid,
    unsigned long *utime,
    unsigned long *stime)
{
    if (pid <= 0 || utime == NULL || stime == NULL)
    {
        return -1;
    }

#if defined(__APPLE__)
    struct proc_taskinfo pti;
    if (proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &pti, sizeof(pti)) == (int)sizeof(pti))
    {
        mach_timebase_info_data_t tb = {1, 1};
        (void)mach_timebase_info(&tb);
        uint64_t denom = (tb.denom > 0) ? tb.denom : 1;
        uint64_t u_ns = (pti.pti_total_user * tb.numer) / denom;
        uint64_t s_ns = (pti.pti_total_system * tb.numer) / denom;
        long clk_tck = sysconf(_SC_CLK_TCK);
        if (clk_tck <= 0)
        {
            clk_tck = 100;
        }
        *utime = (unsigned long)((u_ns * (uint64_t)clk_tck) / 1000000000ULL);
        *stime = (unsigned long)((s_ns * (uint64_t)clk_tck) / 1000000000ULL);
        return 0;
    }
    return -1;
#else
    char path[128];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
    FILE *f = fopen(path, "r");
    if (f == NULL)
    {
        return -1;
    }

    char buf[1024];
    if (fgets(buf, sizeof(buf), f) == NULL)
    {
        fclose(f);
        return -1;
    }
    fclose(f);

    /* Find last closing parenthesis */
    char *p = strrchr(buf, ')');
    if (p == NULL || *(p + 1) == '\0')
    {
        return -1;
    }
    p += 2; /* Skip ') ' */

    char          state;
    int           ppid, pgrp, session, tty_nr, tpgid;
    unsigned int  flags;
    unsigned long minflt, cminflt, majflt, cmajflt;

    if (sscanf(p, "%c %d %d %d %d %d %u %lu %lu %lu %lu %lu %lu",
               &state, &ppid, &pgrp, &session, &tty_nr, &tpgid, &flags,
               &minflt, &cminflt, &majflt, &cmajflt, utime, stime) != 13)
    {
        return -1;
    }

    return 0;
#endif
}
