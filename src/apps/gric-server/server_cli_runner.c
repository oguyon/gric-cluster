/**
 * @file server_cli_runner.c
 * @brief Safe fork/execvp asynchronous CLI job runner without shell invocation.
 */

#define _GNU_SOURCE
#include "server_cli_runner.h"
#include "server_http_utils.h"
#include "server_job_mgmt.h"
#include <ctype.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static int is_allowed_suite_binary(
    const char *cmd)
{
    static const char *const k_allowed[] = {
        "gric-cluster",
        "gric-knn",
        "gric-knn-avg",
        "gric-probe",
        "gric-plot",
        "gric-status",
        "gric-info",
        "gric-help",
        "gric-benchmark",
        "gric-simd-bench",
        "gric-tune",
        "gric-cluster-analysis",
        "gric-dimdensity",
        "gric-ascii2bin",
        "gric-bin2ascii",
        "gric-mktxtseq",
        "gric-mk4dataset",
        "gric-mkclusteredfile",
        "gric-NDmodel",
        "gric-gen-balls",
        "gric-gen-asteroid",
        "gric-asteroid-recon-test",
        "gric-ascii-spot-2-video",
        "gric-txt2stream",
        "gric-stream-to-pipe",
        "milk-fpsexec-gric-cluster",
        "milk-fpsexec-gric-knn",
        "milk-fpsexec-gric-reconstruct",
        NULL
    };

    if (!cmd || cmd[0] == '\0' || strchr(cmd, '/') != NULL || strstr(cmd, "..") != NULL)
    {
        return 0;
    }
    for (int i = 0; k_allowed[i] != NULL; i++)
    {
        if (strcmp(cmd, k_allowed[i]) == 0)
        {
            return 1;
        }
    }
    return 0;
} // is_allowed_suite_binary

static int is_safe_stream_ident(
    const char *s)
{
    if (!s || s[0] == '\0')
    {
        return 0;
    }
    for (size_t i = 0; s[i] != '\0'; i++)
    {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '_' && c != '-')
        {
            return 0;
        }
    }
    return 1;
} // is_safe_stream_ident

static const char *parse_json_string_token(
    const char *quote_ptr,
    char       *out_buf,
    size_t      out_size)
{
    if (!quote_ptr || *quote_ptr != '"' || !out_buf || out_size == 0)
    {
        return NULL;
    }
    const char *p = quote_ptr + 1;
    size_t d = 0;

    while (*p != '\0' && *p != '"')
    {
        char ch = *p;
        if (ch == '\\' && p[1] != '\0')
        {
            p++;
            switch (*p)
            {
                case 'n':
                    ch = '\n';
                    break;
                case 'r':
                    ch = '\r';
                    break;
                case 't':
                    ch = '\t';
                    break;
                default:
                    ch = *p;
                    break;
            }
        }
        if (d + 1 < out_size)
        {
            out_buf[d++] = ch;
        }
        p++;
    }
    if (*p != '"')
    {
        out_buf[0] = '\0';
        return NULL;
    }
    out_buf[d] = '\0';
    return p + 1;
} // parse_json_string_token

static int extract_json_string_field(
    const char *body,
    const char *key,
    char       *out_buf,
    size_t      out_size)
{
    const char *pos = strstr(body, key);
    if (!pos)
    {
        return 0;
    }
    pos += strlen(key);
    while (*pos == ' ' || *pos == '\t' || *pos == '\n' || *pos == '\r')
    {
        pos++;
    }
    return (parse_json_string_token(pos, out_buf, out_size) != NULL);
} // extract_json_string_field

static int parse_json_args_array(
    const char *body,
    char      **argv,
    int         start_argc,
    int         max_argc)
{
    int argc = start_argc;
    const char *a_pos = strstr(body, "\"args\":");
    if (!a_pos)
    {
        return argc;
    }
    const char *bracket = strchr(a_pos, '[');
    if (!bracket)
    {
        return argc;
    }

    const char *cur = bracket + 1;
    char arg_buf[PATH_MAX];
    while (*cur && *cur != ']' && argc < max_argc)
    {
        while (*cur == ' ' || *cur == ',' || *cur == '\n' || *cur == '\r' || *cur == '\t')
        {
            cur++;
        }
        if (*cur == ']')
        {
            break;
        }
        if (*cur == '"')
        {
            const char *next = parse_json_string_token(cur, arg_buf, sizeof(arg_buf));
            if (!next)
            {
                break;
            }
            char *dup_arg = strdup(arg_buf);
            if (dup_arg)
            {
                argv[argc++] = dup_arg;
            }
            cur = next;
        }
        else
        {
            cur++;
        }
    }
    return argc;
} // parse_json_args_array

static pid_t spawn_optional_streamer(
    const ServerConfig *config,
    const char         *body,
    const char         *job_id_buf,
    char               *out_stream_name,
    size_t              stream_name_sz)
{
    out_stream_name[0] = '\0';
    char rel_stream_file[PATH_MAX] = {0};
    if (!extract_json_string_field(body, "\"stream_file\":",
                                   rel_stream_file, sizeof(rel_stream_file)) ||
        rel_stream_file[0] == '\0')
    {
        return 0;
    }

    char safe_stream_file[PATH_MAX];
    if (!sanitize_path(config->workdir, rel_stream_file,
                       safe_stream_file, sizeof(safe_stream_file)))
    {
        return 0;
    }

    char stream_name[256] = {0};
    extract_json_string_field(body, "\"stream_name\":", stream_name, sizeof(stream_name));
    if (!is_safe_stream_ident(stream_name))
    {
        snprintf(stream_name, sizeof(stream_name), "gric_sim_%s", job_id_buf);
    }

    double stream_fps = 100.0;
    const char *fps_pos = strstr(body, "\"stream_fps\":");
    if (fps_pos)
    {
        fps_pos += strlen("\"stream_fps\":");
        while (*fps_pos == ' ' || *fps_pos == ':')
        {
            fps_pos++;
        }
        double v = atof(fps_pos);
        if (v > 0.0 && v <= 100000.0)
        {
            stream_fps = v;
        }
    }

    int stream_loop = 0;
    const char *loop_pos = strstr(body, "\"stream_loop\":");
    if (loop_pos)
    {
        loop_pos += strlen("\"stream_loop\":");
        while (*loop_pos == ' ')
        {
            loop_pos++;
        }
        stream_loop = (strncmp(loop_pos, "true", 4) == 0);
    }

    int stream_cnt2 = 0;
    const char *cnt2_pos = strstr(body, "\"stream_cnt2sync\":");
    if (cnt2_pos)
    {
        cnt2_pos += strlen("\"stream_cnt2sync\":");
        while (*cnt2_pos == ' ')
        {
            cnt2_pos++;
        }
        stream_cnt2 = (strncmp(cnt2_pos, "true", 4) == 0);
    }

    char txt2stream_bin[PATH_MAX];
    if (!check_binary_available(config, "gric-txt2stream",
                                txt2stream_bin, sizeof(txt2stream_bin)))
    {
        return 0;
    }

    char streamer_log[PATH_MAX];
    snprintf(streamer_log, sizeof(streamer_log), "/tmp/gric_streamer_%s.log", job_id_buf);
    char fps_str[32];
    snprintf(fps_str, sizeof(fps_str), "%.1f", stream_fps);

    char *s_argv[16];
    int s_argc = 0;
    s_argv[s_argc++] = txt2stream_bin;
    s_argv[s_argc++] = safe_stream_file;
    s_argv[s_argc++] = stream_name;
    s_argv[s_argc++] = "-fps";
    s_argv[s_argc++] = fps_str;
    if (stream_loop)
    {
        s_argv[s_argc++] = "-loop";
    }
    if (stream_cnt2)
    {
        s_argv[s_argc++] = "-cnt2sync";
    }
    s_argv[s_argc] = NULL;

    pid_t spid = fork();
    if (spid == 0)
    {
        int lflags = O_WRONLY | O_CREAT | O_TRUNC;
#ifdef O_NOFOLLOW
        lflags |= O_NOFOLLOW;
#endif
        int s_fd = open(streamer_log, lflags, 0600);
        if (s_fd >= 0)
        {
            dup2(s_fd, STDOUT_FILENO);
            dup2(s_fd, STDERR_FILENO);
            close(s_fd);
        }
        int cd_ret = chdir(config->workdir);
        (void)cd_ret;
        execv(txt2stream_bin, s_argv);
        _exit(127);
    }
    if (spid > 0)
    {
        snprintf(out_stream_name, stream_name_sz, "%s", stream_name);
        usleep(60000);
        return spid;
    }
    return 0;
} // spawn_optional_streamer

void handle_api_cli_run(
    int                 client_fd,
    const ServerConfig *config,
    const char         *body,
    size_t              body_len)
{
    if (!body || body_len == 0)
    {
        api_send_json(client_fd, 400, "{\"error\":\"Empty command specification\"}");
        return;
    }

    server_reap_jobs();

    char cmd_name[64] = "gric-cluster";
    extract_json_string_field(body, "\"cmd\":", cmd_name, sizeof(cmd_name));

    if (!is_allowed_suite_binary(cmd_name))
    {
        char esc_cmd[160];
        json_escape_str(cmd_name, esc_cmd, sizeof(esc_cmd));
        char err[256];
        snprintf(err, sizeof(err),
                 "{\"error\":\"Disallowed executable '%s'\"}", esc_cmd);
        api_send_json(client_fd, 403, err);
        return;
    }

    char bin_path[PATH_MAX];
    if (!check_binary_available(config, cmd_name, bin_path, sizeof(bin_path)))
    {
        char esc_cmd[160];
        json_escape_str(cmd_name, esc_cmd, sizeof(esc_cmd));
        char err[256];
        snprintf(err, sizeof(err), "{\"error\":\"Executable '%s' not found\"}", esc_cmd);
        api_send_json(client_fd, 400, err);
        return;
    }

    char *argv[128];
    int argc = 0;
    argv[argc] = strdup(bin_path);
    if (!argv[argc])
    {
        api_send_json(client_fd, 500, "{\"error\":\"Memory allocation failed\"}");
        return;
    }
    argc++;
    argc = parse_json_args_array(body, argv, argc, 120);
    argv[argc] = NULL;

    int slot = -1;
    for (int ii = 0; ii < MAX_JOBS; ii++)
    {
        if (!s_jobs[ii].active && (s_jobs[ii].finished || s_jobs[ii].pid == 0))
        {
            slot = ii;
            break;
        }
    }
    if (slot == -1 && s_job_count < MAX_JOBS)
    {
        slot = s_job_count++;
    }
    if (slot == -1)
    {
        for (int i = 0; i < argc; i++)
        {
            free(argv[i]);
        }
        api_send_json(client_fd, 500, "{\"error\":\"Max concurrent job limit reached\"}");
        return;
    }

    CliJob *job = &s_jobs[slot];
    memset(job, 0, sizeof(CliJob));

    time_t now = time(NULL);
    char job_id_str[64];
    snprintf(job_id_str, sizeof(job_id_str), "job_%ld_%d", (long)now, slot);
    snprintf(job->id, sizeof(job->id), "%s", job_id_str);
    snprintf(job->log_path, sizeof(job->log_path), "/tmp/gric_%s.log", job_id_str);
    unlink(job->log_path);

    int lflags = O_WRONLY | O_CREAT | O_TRUNC;
#ifdef O_NOFOLLOW
    lflags |= O_NOFOLLOW;
#endif
    int log_fd = open(job->log_path, lflags, 0600);
    if (log_fd < 0)
    {
        for (int i = 0; i < argc; i++)
        {
            free(argv[i]);
        }
        api_send_json(client_fd, 500, "{\"error\":\"Failed to create job log file\"}");
        return;
    }

    if (strcmp(cmd_name, "gric-cluster") == 0)
    {
        int has_shm_arg = 0;
        for (int i = 1; i < argc; i++)
        {
            if (strcmp(argv[i], "-shm") == 0 || strcmp(argv[i], "-shm-file") == 0)
            {
                has_shm_arg = 1;
                if (i + 1 < argc)
                {
                    snprintf(job->shm_path, sizeof(job->shm_path), "%s", argv[i + 1]);
                }
                break;
            }
        }
        if (!has_shm_arg && argc + 2 < 127)
        {
            snprintf(job->shm_path, sizeof(job->shm_path), "/tmp/gric_shm_%s.shm", job_id_str);
            unlink(job->shm_path);
            argv[argc++] = strdup("-shm");
            argv[argc++] = strdup(job->shm_path);
            argv[argc] = NULL;
        }
    }

    job->streamer_pid = spawn_optional_streamer(
        config, body, job->id, job->stream_name, sizeof(job->stream_name));
    job->start_time = now;
    job->active = 1;

    pid_t pid = fork();
    if (pid < 0)
    {
        close(log_fd);
        job->active = 0;
        if (job->streamer_pid > 0)
        {
            kill(job->streamer_pid, SIGKILL);
            waitpid(job->streamer_pid, NULL, 0);
            job->streamer_pid = 0;
        }
        for (int i = 0; i < argc; i++)
        {
            free(argv[i]);
        }
        api_send_json(client_fd, 500, "{\"error\":\"fork() failed\"}");
        return;
    }

    if (pid == 0)
    {
        setpgid(0, 0);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0)
        {
            dup2(devnull, STDIN_FILENO);
            close(devnull);
        }
        dup2(log_fd, STDOUT_FILENO);
        dup2(log_fd, STDERR_FILENO);
        close(log_fd);
        int cd_ret = chdir(config->workdir);
        (void)cd_ret;
        execv(bin_path, argv);
        _exit(127);
    }

    close(log_fd);
    job->pid = pid;
    for (int i = 0; i < argc; i++)
    {
        free(argv[i]);
    }

    char esc_id[160];
    char esc_log[PATH_MAX * 2];
    char esc_shm[PATH_MAX * 2];
    json_escape_str(job->id, esc_id, sizeof(esc_id));
    json_escape_str(job->log_path, esc_log, sizeof(esc_log));
    json_escape_str(job->shm_path, esc_shm, sizeof(esc_shm));

    char resp[PATH_MAX * 4 + 512];
    snprintf(
        resp, sizeof(resp),
        "{\"status\":\"ok\",\"job_id\":\"%s\",\"pid\":%d,\"log\":\"%s\",\"shm\":\"%s\"}",
        esc_id, (int)pid, esc_log, esc_shm);
    api_send_json(client_fd, 200, resp);
} // handle_api_cli_run
