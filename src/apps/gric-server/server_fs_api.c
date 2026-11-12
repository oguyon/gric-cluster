/**
 * @file server_fs_api.c
 * @brief File system and shared memory listing API handlers.
 */

#define _GNU_SOURCE
#include "server_fs_api.h"
#include "server_http_utils.h"
#include "server_job_mgmt.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef USE_CUDA
#include "gpu/cuda_common.h"
#endif

static int mkdir_p(
    const char *dir_path)
{
    if (!dir_path || dir_path[0] == '\0')
    {
        return -1;
    }

    char tmp[PATH_MAX];
    int n = snprintf(tmp, sizeof(tmp), "%s", dir_path);
    if (n <= 0 || (size_t)n >= sizeof(tmp))
    {
        return -1;
    }

    for (char *p = tmp + 1; *p != '\0'; p++)
    {
        if (*p == '/')
        {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST)
            {
                return -1;
            }
            struct stat st;
            if (lstat(tmp, &st) != 0 || !S_ISDIR(st.st_mode))
            {
                return -1;
            }
            *p = '/';
        }
    }

    if (mkdir(tmp, 0755) != 0 && errno != EEXIST)
    {
        return -1;
    }
    struct stat st;
    if (lstat(tmp, &st) != 0 || !S_ISDIR(st.st_mode))
    {
        return -1;
    }
    return 0;
} // mkdir_p

static FILE *open_safe_write_stream(
    const ServerConfig *config,
    const char         *rel_path,
    int                 is_append)
{
    char full_path[PATH_MAX];
    if (!sanitize_path(config->workdir, rel_path, full_path, sizeof(full_path)))
    {
        return NULL;
    }

    char dir_copy[PATH_MAX];
    snprintf(dir_copy, sizeof(dir_copy), "%s", full_path);
    char *slash = strrchr(dir_copy, '/');
    if (slash && slash != dir_copy)
    {
        *slash = '\0';
        if (mkdir_p(dir_copy) != 0)
        {
            return NULL;
        }
    }

    if (!sanitize_path(config->workdir, rel_path, full_path, sizeof(full_path)))
    {
        return NULL;
    }

    int flags = O_WRONLY | O_CREAT | (is_append ? O_APPEND : O_TRUNC);
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    int fd = open(full_path, flags, 0644);
    if (fd < 0)
    {
        return NULL;
    }
    FILE *f = fdopen(fd, is_append ? "ab" : "wb");
    if (!f)
    {
        close(fd);
    }
    return f;
} // open_safe_write_stream

void handle_api_info(
    int                 client_fd,
    const ServerConfig *config)
{
    char bin_buf[PATH_MAX];
    int has_cluster = check_binary_available(config, "gric-cluster", bin_buf, sizeof(bin_buf));
    int has_knn = check_binary_available(config, "gric-knn", bin_buf, sizeof(bin_buf));
    int has_status = check_binary_available(config, "gric-status", bin_buf, sizeof(bin_buf));
    int has_txt2stream = check_binary_available(
        config, "gric-txt2stream", bin_buf, sizeof(bin_buf));
    int has_dimdensity = check_binary_available(
        config, "gric-dimdensity", bin_buf, sizeof(bin_buf));
    int has_gen_asteroid = check_binary_available(
        config, "gric-gen-asteroid", bin_buf, sizeof(bin_buf));

    long ncpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus < 1)
    {
        ncpus = 1;
    }

    int has_gpu = 0;
    char gpu_name[128] = "";
    size_t gpu_total_mem = 0;
    size_t gpu_free_mem = 0;
#ifdef USE_CUDA
    if (gric_cuda_is_available())
    {
        has_gpu = 1;
        gric_cuda_get_device_info(
            0, gpu_name, sizeof(gpu_name), &gpu_total_mem, &gpu_free_mem);
    }
#endif

    char esc_cwd[PATH_MAX * 2];
    char esc_gpu[256];
    json_escape_str(config->workdir, esc_cwd, sizeof(esc_cwd));
    json_escape_str(gpu_name, esc_gpu, sizeof(esc_gpu));

    char resp[PATH_MAX * 2 + 1024];
    snprintf(
        resp, sizeof(resp),
        "{\n"
        "  \"status\": \"ok\",\n"
        "  \"mode\": \"desktop\",\n"
        "  \"cwd\": \"%s\",\n"
        "  \"cpus\": %ld,\n"
        "  \"binaries\": {\n"
        "    \"gric-cluster\": %s,\n"
        "    \"gric-knn\": %s,\n"
        "    \"gric-status\": %s,\n"
        "    \"gric-txt2stream\": %s,\n"
        "    \"gric-dimdensity\": %s,\n"
        "    \"gric-gen-asteroid\": %s\n"
        "  },\n"
        "  \"gpu\": {\n"
        "    \"available\": %s,\n"
        "    \"name\": \"%s\",\n"
        "    \"total_memory_mb\": %zu,\n"
        "    \"free_memory_mb\": %zu\n"
        "  }\n"
        "}\n",
        esc_cwd, ncpus,
        has_cluster ? "true" : "false",
        has_knn ? "true" : "false",
        has_status ? "true" : "false",
        has_txt2stream ? "true" : "false",
        has_dimdensity ? "true" : "false",
        has_gen_asteroid ? "true" : "false",
        has_gpu ? "true" : "false",
        esc_gpu,
        gpu_total_mem / (1024 * 1024),
        gpu_free_mem / (1024 * 1024));

    api_send_json(client_fd, 200, resp);
} // handle_api_info

void handle_api_files(
    int                 client_fd,
    const ServerConfig *config,
    const char         *query)
{
    char sub_dir[PATH_MAX] = "";
    char target_dir[PATH_MAX];

    if (query && get_query_param(query, "dir", sub_dir, sizeof(sub_dir)) && sub_dir[0] != '\0')
    {
        if (!sanitize_path(config->workdir, sub_dir, target_dir, sizeof(target_dir)))
        {
            api_send_json(client_fd, 400, "{\"error\":\"Invalid directory path\"}");
            return;
        }
    }
    else
    {
        snprintf(target_dir, sizeof(target_dir), "%s", config->workdir);
    }

    DIR *dir = opendir(target_dir);
    if (!dir)
    {
        api_send_json(client_fd, 404, "{\"error\":\"Failed to open directory\"}");
        return;
    }

    size_t buf_cap = 65536;
    char *buf = (char *)malloc(buf_cap);
    if (!buf)
    {
        closedir(dir);
        api_send_json(client_fd, 500, "{\"error\":\"Out of memory\"}");
        return;
    }

    char esc_dir[PATH_MAX * 2];
    json_escape_str(sub_dir, esc_dir, sizeof(esc_dir));
    size_t buf_len = (size_t)snprintf(buf, buf_cap, "{\"dir\":\"%s\",\"files\":[", esc_dir);

    struct dirent *entry = NULL;
    int first = 1;

    while ((entry = readdir(dir)) != NULL)
    {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
        {
            continue;
        }

        char full_path[PATH_MAX];
        int pw = snprintf(full_path, sizeof(full_path), "%s/%s", target_dir, entry->d_name);
        if (pw <= 0 || (size_t)pw >= sizeof(full_path))
        {
            continue;
        }

        struct stat st;
        if (lstat(full_path, &st) != 0 || S_ISLNK(st.st_mode))
        {
            continue;
        }

        int is_dir = S_ISDIR(st.st_mode);
        const char *dot = strrchr(entry->d_name, '.');
        const char *ext = dot ? dot + 1 : "";

        int is_relevant = is_dir ||
                          strcasecmp(ext, "txt") == 0 || strcasecmp(ext, "csv") == 0 ||
                          strcasecmp(ext, "dat") == 0 || strcasecmp(ext, "fits") == 0 ||
                          strcasecmp(ext, "bin") == 0 || strcasecmp(ext, "log") == 0 ||
                          strcasecmp(ext, "json") == 0;
        if (!is_relevant)
        {
            continue;
        }

        char esc_name[512];
        char esc_ext[64];
        json_escape_str(entry->d_name, esc_name, sizeof(esc_name));
        json_escape_str(ext, esc_ext, sizeof(esc_ext));

        char item[1024];
        int item_len = snprintf(
            item, sizeof(item),
            "%s{\"name\":\"%s\",\"size\":%ld,\"mtime\":%ld,\"is_dir\":%s,\"ext\":\"%s\"}",
            first ? "" : ",",
            esc_name,
            (long)st.st_size,
            (long)st.st_mtime,
            is_dir ? "true" : "false",
            esc_ext);
        if (item_len <= 0 || (size_t)item_len >= sizeof(item))
        {
            continue;
        }
        first = 0;

        if (buf_len + (size_t)item_len + 32 >= buf_cap)
        {
            buf_cap *= 2;
            char *new_buf = (char *)realloc(buf, buf_cap);
            if (!new_buf)
            {
                break;
            }
            buf = new_buf;
        }

        memcpy(buf + buf_len, item, (size_t)item_len);
        buf_len += (size_t)item_len;
    }

    closedir(dir);
    snprintf(buf + buf_len, buf_cap - buf_len, "]}");
    api_send_json(client_fd, 200, buf);
    free(buf);
} // handle_api_files

void handle_api_file_read(
    int                 client_fd,
    const ServerConfig *config,
    const char         *query)
{
    char rel_path[PATH_MAX];
    if (!get_query_param(query, "path", rel_path, sizeof(rel_path)))
    {
        api_send_json(client_fd, 400, "{\"error\":\"Missing 'path' query parameter\"}");
        return;
    }

    char full_path[PATH_MAX];
    if (!sanitize_path(config->workdir, rel_path, full_path, sizeof(full_path)))
    {
        api_send_json(client_fd, 400, "{\"error\":\"Invalid file path\"}");
        return;
    }

    struct stat st;
    if (stat(full_path, &st) != 0 || !S_ISREG(st.st_mode))
    {
        api_send_json(client_fd, 404, "{\"error\":\"File not found\"}");
        return;
    }
    if (st.st_size < 0 || st.st_size > 100L * 1024L * 1024L)
    {
        api_send_json(client_fd, 400, "{\"error\":\"File too large or invalid\"}");
        return;
    }

    FILE *f = fopen(full_path, "rb");
    if (!f)
    {
        api_send_json(client_fd, 404, "{\"error\":\"File not found\"}");
        return;
    }

    char *content = (char *)malloc((size_t)st.st_size + 1);
    if (!content)
    {
        fclose(f);
        api_send_json(client_fd, 500, "{\"error\":\"Memory allocation failed\"}");
        return;
    }

    size_t read_bytes = fread(content, 1, (size_t)st.st_size, f);
    fclose(f);
    content[read_bytes] = '\0';

    const char *content_type = "text/plain; charset=utf-8";
    const char *ext = strrchr(rel_path, '.');
    if (ext && (strcmp(ext, ".bin") == 0 || strcmp(ext, ".fits") == 0 ||
                strcmp(ext, ".png") == 0 || strcmp(ext, ".mp4") == 0))
    {
        content_type = "application/octet-stream";
    }

    api_send_response(client_fd, 200, content_type, content, read_bytes);
    free(content);
} // handle_api_file_read

static void write_unescaped_json_content(
    FILE       *f,
    const char *c_start,
    const char *body_end)
{
    if (*c_start != '"')
    {
        if (body_end > c_start)
        {
            fwrite(c_start, 1, (size_t)(body_end - c_start), f);
        }
        return;
    }

    const char *p = c_start + 1;
    while (p < body_end && *p != '"')
    {
        if (*p == '\\' && (p + 1 < body_end))
        {
            p++;
            switch (*p)
            {
                case 'n':
                    fputc('\n', f);
                    break;
                case 't':
                    fputc('\t', f);
                    break;
                case 'r':
                    fputc('\r', f);
                    break;
                default:
                    fputc(*p, f);
                    break;
            }
        }
        else
        {
            fputc(*p, f);
        }
        p++;
    }
} // write_unescaped_json_content

void handle_api_file_write(
    int                 client_fd,
    const ServerConfig *config,
    const char         *query,
    const char         *body,
    size_t              body_len)
{
    char rel_path[PATH_MAX];
    rel_path[0] = '\0';

    if (query != NULL && get_query_param(query, "path", rel_path, sizeof(rel_path)))
    {
        char app_val[16];
        int is_append = (get_query_param(query, "append", app_val, sizeof(app_val)) &&
                         (strcmp(app_val, "true") == 0 || strcmp(app_val, "1") == 0));

        char check_path[PATH_MAX];
        if (!sanitize_path(config->workdir, rel_path, check_path, sizeof(check_path)))
        {
            api_send_json(client_fd, 400, "{\"error\":\"Invalid target file path\"}");
            return;
        }

        FILE *f = open_safe_write_stream(config, rel_path, is_append);
        if (!f)
        {
            api_send_json(client_fd, 500, "{\"error\":\"Failed to open file for writing\"}");
            return;
        }
        if (body != NULL && body_len > 0)
        {
            fwrite(body, 1, body_len, f);
        }
        fclose(f);
        api_send_json(client_fd, 200, "{\"status\":\"ok\",\"written\":true}");
        return;
    }

    if (!body || body_len == 0)
    {
        api_send_json(client_fd, 400, "{\"error\":\"Empty write payload\"}");
        return;
    }

    const char *p_start = strstr(body, "\"path\":");
    if (!p_start)
    {
        api_send_json(client_fd, 400, "{\"error\":\"Missing 'path' field in JSON\"}");
        return;
    }
    p_start += strlen("\"path\":");
    while (*p_start == ' ' || *p_start == '"')
    {
        p_start++;
    }
    const char *p_end = strchr(p_start, '"');
    if (!p_end)
    {
        api_send_json(client_fd, 400, "{\"error\":\"Malformed 'path' in JSON\"}");
        return;
    }

    size_t path_len = (size_t)(p_end - p_start);
    if (path_len >= sizeof(rel_path))
    {
        path_len = sizeof(rel_path) - 1;
    }
    memcpy(rel_path, p_start, path_len);
    rel_path[path_len] = '\0';

    const char *c_start = strstr(p_end, "\"content\":");
    if (!c_start)
    {
        api_send_json(client_fd, 400, "{\"error\":\"Missing 'content' field in JSON\"}");
        return;
    }
    c_start += strlen("\"content\":");
    while (*c_start == ' ')
    {
        c_start++;
    }

    char check_path[PATH_MAX];
    if (!sanitize_path(config->workdir, rel_path, check_path, sizeof(check_path)))
    {
        api_send_json(client_fd, 400, "{\"error\":\"Invalid target file path\"}");
        return;
    }

    int is_append = 0;
    const char *a_start = strstr(body, "\"append\":");
    if (a_start)
    {
        a_start += strlen("\"append\":");
        while (*a_start == ' ')
        {
            a_start++;
        }
        if (strncmp(a_start, "true", 4) == 0 || *a_start == '1')
        {
            is_append = 1;
        }
    }

    FILE *f = open_safe_write_stream(config, rel_path, is_append);
    if (!f)
    {
        api_send_json(client_fd, 500, "{\"error\":\"Failed to create file for writing\"}");
        return;
    }

    write_unescaped_json_content(f, c_start, body + body_len);
    fclose(f);
    api_send_json(client_fd, 200, "{\"status\":\"ok\",\"written\":true}");
} // handle_api_file_write

void handle_api_shm_list(
    int client_fd)
{
    const char *dirs[3] = { getenv("MILK_SHM_DIR"), "/dev/shm", "/tmp" };
    size_t cap = 8192;
    char *json = (char *)malloc(cap);
    if (!json)
    {
        api_send_json(client_fd, 500, "{\"error\":\"Memory allocation failed\"}");
        return;
    }

    size_t len = (size_t)snprintf(json, cap, "{\"streams\":[");
    int first = 1;

    for (int di = 0; di < 3; di++)
    {
        if (!dirs[di] || dirs[di][0] == '\0')
        {
            continue;
        }
        int dup_dir = 0;
        for (int prev = 0; prev < di; prev++)
        {
            if (dirs[prev] && strcmp(dirs[prev], dirs[di]) == 0)
            {
                dup_dir = 1;
                break;
            }
        }
        if (dup_dir)
        {
            continue;
        }

        DIR *d = opendir(dirs[di]);
        if (!d)
        {
            continue;
        }

        struct dirent *ent;
        while ((ent = readdir(d)) != NULL)
        {
            if (ent->d_name[0] == '.')
            {
                continue;
            }
            const char *dot = strstr(ent->d_name, ".im.shm");
            if (!dot || strcmp(dot, ".im.shm") != 0)
            {
                continue;
            }

            char stream_name[256];
            size_t name_len = (size_t)(dot - ent->d_name);
            if (name_len >= sizeof(stream_name))
            {
                name_len = sizeof(stream_name) - 1;
            }
            memcpy(stream_name, ent->d_name, name_len);
            stream_name[name_len] = '\0';

            char fullpath[PATH_MAX];
            int pw = snprintf(fullpath, sizeof(fullpath), "%s/%s", dirs[di], ent->d_name);
            uint64_t fsz = 0;
            struct stat st;
            if (pw > 0 && (size_t)pw < sizeof(fullpath) &&
                lstat(fullpath, &st) == 0 && S_ISREG(st.st_mode))
            {
                fsz = (uint64_t)st.st_size;
            }
            else
            {
                continue;
            }

            char esc_sname[512];
            char esc_fname[512];
            json_escape_str(stream_name, esc_sname, sizeof(esc_sname));
            json_escape_str(ent->d_name, esc_fname, sizeof(esc_fname));

            char entry[1280];
            int elen = snprintf(
                entry, sizeof(entry),
                "%s{\"name\":\"%s\",\"type\":\"ImageStreamIO\",\"file\":\"%s\",\"size\":%llu}",
                first ? "" : ",", esc_sname, esc_fname, (unsigned long long)fsz);
            if (elen <= 0 || (size_t)elen >= sizeof(entry))
            {
                continue;
            }
            first = 0;

            if (len + (size_t)elen + 16 >= cap)
            {
                cap *= 2;
                char *expanded = (char *)realloc(json, cap);
                if (!expanded)
                {
                    break;
                }
                json = expanded;
            }
            memcpy(json + len, entry, (size_t)elen);
            len += (size_t)elen;
        }
        closedir(d);
    }

    snprintf(json + len, cap - len, "]}");
    api_send_json(client_fd, 200, json);
    free(json);
} // handle_api_shm_list

void handle_api_shm_telemetry(
    int         client_fd,
    const char *query)
{
    char path[PATH_MAX] = "";
    if (!get_query_param(query, "path", path, sizeof(path)))
    {
        api_send_json(client_fd, 400, "{\"error\":\"Missing path parameter\"}");
        return;
    }

    char telemetry_json[4096] = "";
    if (!format_shm_telemetry_json(path, telemetry_json, sizeof(telemetry_json)))
    {
        api_send_json(client_fd, 404, "{\"error\":\"Invalid or unreadable SHM status file\"}");
        return;
    }

    char resp[5000];
    snprintf(resp, sizeof(resp), "{\n  \"status\": \"ok\",\n%s\n}", telemetry_json);
    api_send_json(client_fd, 200, resp);
} // handle_api_shm_telemetry
