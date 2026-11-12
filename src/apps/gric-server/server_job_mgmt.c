/**
 * @file server_job_mgmt.c
 * @brief Background CLI job management and process table.
 */

#define _GNU_SOURCE
#include "server_job_mgmt.h"
#include "cluster_shm.h"
#include "server_http_utils.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

CliJob s_jobs[MAX_JOBS];
int    s_job_count = 0;

static int run_cmd_quiet(
    char *const argv[])
{
    pid_t pid = fork();
    if (pid < 0)
    {
        return -1;
    }
    if (pid == 0)
    {
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0)
        {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execvp(argv[0], argv);
        _exit(127);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0)
    {
        if (errno != EINTR)
        {
            return -1;
        }
    }
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
} // run_cmd_quiet

int ensure_tmux_session(
    const ServerConfig *config)
{
    char *check_argv[] = { "tmux", "has-session", "-t", "gric_cli", NULL };
    if (run_cmd_quiet(check_argv) == 0)
    {
        return 1;
    }

    char dir_arg[PATH_MAX];
    snprintf(dir_arg, sizeof(dir_arg), "%s", config ? config->workdir : ".");
    char *new_argv[] = {
        "tmux", "new-session", "-d", "-s", "gric_cli", "-c", dir_arg, "bash", NULL
    };
    return (run_cmd_quiet(new_argv) == 0);
} // ensure_tmux_session

void stop_tmux_session(
    void)
{
    char *kill_argv[] = { "tmux", "kill-session", "-t", "gric_cli", NULL };
    (void)run_cmd_quiet(kill_argv);
} // stop_tmux_session

void handle_api_cli_session_init(
    int                 client_fd,
    const ServerConfig *config)
{
    int ok = ensure_tmux_session(config);
    char resp[256];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"ok\",\"session\":\"gric_cli\",\"active\":%s}",
             ok ? "true" : "false");
    api_send_json(client_fd, 200, resp);
} // handle_api_cli_session_init

void handle_api_cli_session_stop(
    int client_fd)
{
    stop_tmux_session();
    api_send_json(client_fd, 200,
                  "{\"status\":\"ok\",\"session\":\"gric_cli\",\"active\":false}");
} // handle_api_cli_session_stop

void handle_api_cli_session_status(
    int client_fd)
{
    char *check_argv[] = { "tmux", "has-session", "-t", "gric_cli", NULL };
    int exists = (run_cmd_quiet(check_argv) == 0);
    char resp[256];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"ok\",\"session\":\"gric_cli\",\"exists\":%s}",
             exists ? "true" : "false");
    api_send_json(client_fd, 200, resp);
} // handle_api_cli_session_status

static void terminate_and_reap(
    pid_t *pid_ptr,
    int    kill_pgroup)
{
    if (!pid_ptr || *pid_ptr <= 0)
    {
        return;
    }
    pid_t pid = *pid_ptr;
    if (kill_pgroup)
    {
        kill(-pid, SIGTERM);
    }
    kill(pid, SIGTERM);

    int status = 0;
    for (int i = 0; i < 10; i++)
    {
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid || (r < 0 && errno == ECHILD))
        {
            *pid_ptr = 0;
            return;
        }
        usleep(5000);
    }

    if (kill_pgroup)
    {
        kill(-pid, SIGKILL);
    }
    kill(pid, SIGKILL);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
    {
        /* Retry on interrupted waitpid */
    }
    *pid_ptr = 0;
} // terminate_and_reap

static void cleanup_stream_shm(
    char *stream_name)
{
    if (!stream_name || stream_name[0] == '\0')
    {
        return;
    }
    if (strchr(stream_name, '/') != NULL || strstr(stream_name, "..") != NULL)
    {
        stream_name[0] = '\0';
        return;
    }

    const char *dirs[3] = { getenv("MILK_SHM_DIR"), "/dev/shm", "/tmp" };
    const char *exts[2] = { ".im.shm", ".sem.shm" };

    for (int d = 0; d < 3; d++)
    {
        if (!dirs[d] || dirs[d][0] == '\0')
        {
            continue;
        }
        for (int e = 0; e < 2; e++)
        {
            char p[PATH_MAX];
            int w = snprintf(p, sizeof(p), "%s/%s%s", dirs[d], stream_name, exts[e]);
            if (w > 0 && (size_t)w < sizeof(p))
            {
                struct stat st;
                if (lstat(p, &st) == 0 && S_ISREG(st.st_mode))
                {
                    unlink(p);
                }
            }
        }
    }
    stream_name[0] = '\0';
} // cleanup_stream_shm

static void reap_single_job(
    CliJob *job)
{
    if (!job || !job->active || job->pid <= 0)
    {
        return;
    }

    int status = 0;
    pid_t res = waitpid(job->pid, &status, WNOHANG);
    if (res == job->pid || (res < 0 && errno == ECHILD))
    {
        job->active = 0;
        job->finished = 1;
        if (res == job->pid)
        {
            if (WIFEXITED(status))
            {
                job->exit_code = WEXITSTATUS(status);
            }
            else if (WIFSIGNALED(status))
            {
                job->exit_code = 128 + WTERMSIG(status);
            }
        }
        terminate_and_reap(&job->streamer_pid, 0);
        cleanup_stream_shm(job->stream_name);
    }
} // reap_single_job

void server_reap_jobs(
    void)
{
    for (int ii = 0; ii < MAX_JOBS; ii++)
    {
        reap_single_job(&s_jobs[ii]);
    }
} // server_reap_jobs

static int open_safe_shm_file(
    const char *shm_path)
{
    if (!shm_path || shm_path[0] == '\0' || strstr(shm_path, "..") != NULL)
    {
        return -1;
    }

    int flags = O_RDONLY | O_NONBLOCK;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif

    char resolved[PATH_MAX];
    if (shm_path[0] == '/')
    {
        const char *milk_dir = getenv("MILK_SHM_DIR");
        size_t mlen = (milk_dir && milk_dir[0] != '\0') ? strlen(milk_dir) : 0;
        int allowed = (strncmp(shm_path, "/tmp/", 5) == 0 ||
                       strncmp(shm_path, "/dev/shm/", 9) == 0 ||
                       (mlen > 0 && strncmp(shm_path, milk_dir, mlen) == 0 &&
                        (shm_path[mlen] == '/' || shm_path[mlen] == '\0')));
        if (!allowed)
        {
            return -1;
        }
        int fd = open(shm_path, flags);
        if (fd < 0)
        {
            return -1;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
        {
            close(fd);
            return -1;
        }
        return fd;
    }

    if (strchr(shm_path, '/') != NULL)
    {
        return -1;
    }

    const char *dirs[3] = { getenv("MILK_SHM_DIR"), "/dev/shm", "/tmp" };
    for (int d = 0; d < 3; d++)
    {
        if (!dirs[d] || dirs[d][0] == '\0')
        {
            continue;
        }
        int w = snprintf(resolved, sizeof(resolved), "%s/%s", dirs[d], shm_path);
        if (w <= 0 || (size_t)w >= sizeof(resolved))
        {
            continue;
        }
        int fd = open(resolved, flags);
        if (fd >= 0)
        {
            struct stat st;
            if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode))
            {
                return fd;
            }
            close(fd);
        }
    }
    return -1;
} // open_safe_shm_file

int format_shm_telemetry_json(
    const char *shm_path,
    char       *out_buf,
    size_t      out_size)
{
    if (!out_buf || out_size == 0)
    {
        return 0;
    }

    int fd = open_safe_shm_file(shm_path);
    if (fd < 0)
    {
        return 0;
    }

    GricClusterShmStatus st;
    ssize_t rd = read(fd, &st, sizeof(st));
    close(fd);

    if (rd < (ssize_t)sizeof(st) || st.magic != GRIC_SHM_MAGIC)
    {
        return 0;
    }

    double progress = (st.total_frames > 0)
                          ? ((double)st.total_frames_processed / (double)st.total_frames)
                          : 0.0;
    if (progress > 1.0)
    {
        progress = 1.0;
    }

    const char *state_str = "init";
    if (st.status_state == GRIC_STATUS_RUNNING)
    {
        state_str = "running";
    }
    else if (st.status_state == GRIC_STATUS_SUCCESS)
    {
        state_str = "success";
    }
    else if (st.status_state == GRIC_STATUS_ERROR)
    {
        state_str = "error";
    }
    else if (st.status_state == GRIC_STATUS_ABORTED)
    {
        state_str = "aborted";
    }

    int written = snprintf(
        out_buf, out_size,
        "  \"telemetry\": {\n"
        "    \"version\": %u,\n"
        "    \"pid\": %u,\n"
        "    \"state\": \"%s\",\n"
        "    \"total_frames\": %llu,\n"
        "    \"processed_frames\": %llu,\n"
        "    \"progress\": %.4f,\n"
        "    \"num_clusters\": %u,\n"
        "    \"num_new_clusters\": %llu,\n"
        "    \"framedist_calls\": %llu,\n"
        "    \"framedist_sample\": %llu,\n"
        "    \"framedist_intercluster\": %llu,\n"
        "    \"clusters_pruned\": %llu,\n"
        "    \"total_missed_frames\": %llu,\n"
        "    \"elapsed_ms\": %.2f,\n"
        "    \"last_assignment_dist\": %.6f,\n"
        "    \"memory_rss_kb\": %llu,\n"
        "    \"active_threads\": %u,\n"
        "    \"last_frame_dists\": %llu,\n"
        "    \"last_frame_dfc\": %llu,\n"
        "    \"last_frame_dcc\": %llu,\n"
        "    \"stream_lag\": %ld,\n"
        "    \"step_timers\": {\n"
        "      \"io_ms\": %.2f,\n"
        "      \"step_1\": %.2f,\n"
        "      \"step_2\": %.2f,\n"
        "      \"step_3a\": %.2f,\n"
        "      \"step_3b\": %.2f,\n"
        "      \"step_3b_score\": %.2f,\n"
        "      \"step_3b_filter\": %.2f,\n"
        "      \"step_3b_eval\": %.2f,\n"
        "      \"step_3c\": %.2f,\n"
        "      \"step_4\": %.2f,\n"
        "      \"step_5\": %.2f,\n"
        "      \"refine_ms\": %.2f\n"
        "    },\n"
        "    \"entropy\": {\n"
        "      \"last_initial\": %.4f,\n"
        "      \"avg_initial\": %.4f,\n"
        "      \"gate_ratio\": %.4f\n"
        "    },\n"
        "    \"memo_hits\": %llu,\n"
        "    \"memo_lookups\": %llu,\n"
        "    \"memo_cache_entries\": %llu,\n"
        "    \"memo_cache_capacity\": %llu\n"
        "  }",
        st.version, st.pid, state_str,
        (unsigned long long)st.total_frames,
        (unsigned long long)st.total_frames_processed,
        progress, st.num_clusters,
        (unsigned long long)st.num_new_clusters,
        (unsigned long long)st.framedist_calls,
        (unsigned long long)st.framedist_calls_sample,
        (unsigned long long)st.framedist_calls_intercluster,
        (unsigned long long)st.clusters_pruned,
        (unsigned long long)st.total_missed_frames,
        st.elapsed_ms, st.last_assignment_dist,
        (unsigned long long)st.memory_rss_kb, st.active_threads,
        (unsigned long long)st.last_frame_dists,
        (unsigned long long)st.last_frame_dfc,
        (unsigned long long)st.last_frame_dcc,
        st.stream_lag,
        st.time_io_ms, st.time_step_1, st.time_step_2, st.time_step_3a,
        st.time_step_3b, st.time_step_3b_score, st.time_step_3b_filter,
        st.time_step_3b_eval, st.time_step_3c, st.time_step_4,
        st.time_step_5, st.time_step_refine,
        st.entropy_last_initial, st.entropy_avg_initial, st.entropy_gate_ratio,
        (unsigned long long)st.memo_hits, (unsigned long long)st.memo_lookups,
        (unsigned long long)st.memo_cache_entries,
        (unsigned long long)st.memo_cache_capacity);

    if (written <= 0 || (size_t)written >= out_size)
    {
        out_buf[0] = '\0';
        return 0;
    }
    return written;
} // format_shm_telemetry_json

static size_t read_job_log_slice(
    const char *log_path,
    long        offset,
    char       *chunk,
    size_t      chunk_cap,
    long       *next_offset)
{
    *next_offset = offset;
    if (!chunk || chunk_cap == 0)
    {
        return 0;
    }
    chunk[0] = '\0';

    FILE *lf = fopen(log_path, "rb");
    if (!lf)
    {
        return 0;
    }
    size_t chunk_len = 0;
    if (fseek(lf, 0, SEEK_END) == 0)
    {
        long total_len = ftell(lf);
        if (total_len > offset && fseek(lf, offset, SEEK_SET) == 0)
        {
            size_t to_read = (size_t)(total_len - offset);
            if (to_read > chunk_cap - 1)
            {
                to_read = chunk_cap - 1;
            }
            chunk_len = fread(chunk, 1, to_read, lf);
            *next_offset = offset + (long)chunk_len;
        }
    }
    fclose(lf);
    chunk[chunk_len] = '\0';
    return chunk_len;
} // read_job_log_slice

void handle_api_cli_status(
    int                 client_fd,
    const ServerConfig *config,
    const char         *query)
{
    (void)config;
    char job_id[64];
    if (!get_query_param(query, "job_id", job_id, sizeof(job_id)))
    {
        api_send_json(client_fd, 400, "{\"error\":\"Missing job_id parameter\"}");
        return;
    }

    char offset_str[32] = "0";
    get_query_param(query, "offset", offset_str, sizeof(offset_str));
    long offset = atol(offset_str);
    if (offset < 0)
    {
        offset = 0;
    }

    CliJob *job = NULL;
    for (int ii = 0; ii < MAX_JOBS; ii++)
    {
        if ((s_jobs[ii].pid > 0 || s_jobs[ii].finished) &&
            strcmp(s_jobs[ii].id, job_id) == 0)
        {
            job = &s_jobs[ii];
            break;
        }
    }

    if (!job)
    {
        api_send_json(client_fd, 404, "{\"error\":\"Job not found\"}");
        return;
    }

    reap_single_job(job);

    size_t chunk_cap = 65536;
    char *chunk = (char *)malloc(chunk_cap);
    long next_offset = offset;
    size_t chunk_len = read_job_log_slice(
        job->log_path, offset, chunk, chunk_cap, &next_offset);

    char telemetry_json[4096] = "";
    int has_telemetry = 0;
    if (job->shm_path[0] != '\0')
    {
        has_telemetry = format_shm_telemetry_json(
            job->shm_path, telemetry_json, sizeof(telemetry_json));
    }

    size_t esc_cap = chunk_len * 6 + 16;
    char *esc_output = (char *)malloc(esc_cap);
    size_t json_cap = esc_cap + sizeof(telemetry_json) + 1024;
    char *json_resp = (char *)malloc(json_cap);
    if (!esc_output || !json_resp)
    {
        free(chunk);
        free(esc_output);
        free(json_resp);
        api_send_json(client_fd, 500, "{\"error\":\"Memory allocation failed\"}");
        return;
    }

    json_escape_str(chunk ? chunk : "", esc_output, esc_cap);
    char esc_job_id[160];
    json_escape_str(job->id, esc_job_id, sizeof(esc_job_id));

    snprintf(
        json_resp, json_cap,
        "{\n"
        "  \"job_id\": \"%s\",\n"
        "  \"status\": \"%s\",\n"
        "  \"active\": %s,\n"
        "  \"exit_code\": %d,\n"
        "  \"offset\": %ld,\n"
        "  \"output\": \"%s\"%s%s\n}",
        esc_job_id,
        job->active ? "running" : (job->exit_code == 0 ? "completed" : "failed"),
        job->active ? "true" : "false",
        job->exit_code,
        next_offset,
        esc_output,
        has_telemetry ? ",\n" : "",
        has_telemetry ? telemetry_json : "");

    api_send_json(client_fd, 200, json_resp);
    free(chunk);
    free(esc_output);
    free(json_resp);
} // handle_api_cli_status

void handle_api_cli_kill(
    int         client_fd,
    const char *body)
{
    if (!body)
    {
        api_send_json(client_fd, 400, "{\"error\":\"Missing request body\"}");
        return;
    }

    char job_id[64] = {0};
    const char *id_key = "\"job_id\":";
    const char *pos = strstr(body, id_key);
    if (pos)
    {
        pos += strlen(id_key);
        while (*pos == ' ' || *pos == '"')
        {
            pos++;
        }
        const char *end = strchr(pos, '"');
        if (end && (size_t)(end - pos) < sizeof(job_id))
        {
            memcpy(job_id, pos, (size_t)(end - pos));
            job_id[end - pos] = '\0';
        }
    }

    if (job_id[0] == '\0')
    {
        api_send_json(client_fd, 400, "{\"error\":\"Missing job_id field\"}");
        return;
    }

    for (int ii = 0; ii < MAX_JOBS; ii++)
    {
        if (s_jobs[ii].active && s_jobs[ii].pid > 0 &&
            strcmp(s_jobs[ii].id, job_id) == 0)
        {
            terminate_and_reap(&s_jobs[ii].streamer_pid, 0);
            cleanup_stream_shm(s_jobs[ii].stream_name);
            terminate_and_reap(&s_jobs[ii].pid, 1);
            s_jobs[ii].active = 0;
            s_jobs[ii].finished = 1;
            s_jobs[ii].exit_code = 137;
            api_send_json(client_fd, 200, "{\"status\":\"ok\",\"killed\":true}");
            return;
        }
    }

    api_send_json(client_fd, 404, "{\"error\":\"Active job not found\"}");
} // handle_api_cli_kill

void server_jobs_cleanup(
    void)
{
    stop_tmux_session();
    for (int ii = 0; ii < MAX_JOBS; ii++)
    {
        terminate_and_reap(&s_jobs[ii].streamer_pid, 0);
        cleanup_stream_shm(s_jobs[ii].stream_name);
        if (s_jobs[ii].active && s_jobs[ii].pid > 0)
        {
            terminate_and_reap(&s_jobs[ii].pid, 1);
            s_jobs[ii].active = 0;
        }
        if (s_jobs[ii].log_path[0] != '\0')
        {
            unlink(s_jobs[ii].log_path);
        }
        if (s_jobs[ii].shm_path[0] != '\0')
        {
            unlink(s_jobs[ii].shm_path);
        }
    }
} // server_jobs_cleanup
