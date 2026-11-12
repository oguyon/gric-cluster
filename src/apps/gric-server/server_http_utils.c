/**
 * @file server_http_utils.c
 * @brief HTTP helper functions, URL decoding, query parsing, and binary discovery.
 */

#define _GNU_SOURCE
#include "server_http_utils.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static char s_cors_origin[128] = "";

int write_all(
    int         fd,
    const void *buf,
    size_t      len)
{
    const char *ptr = (const char *)buf;
    size_t sent = 0;

    while (sent < len)
    {
#ifdef MSG_NOSIGNAL
        ssize_t nw = send(fd, ptr + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t nw = write(fd, ptr + sent, len - sent);
#endif
        if (nw < 0)
        {
            if (errno == EINTR)
            {
                continue;
            }
            return -1;
        }
        if (nw == 0)
        {
            return -1;
        }
        sent += (size_t)nw;
    }
    return 0;
} // write_all

static int match_localhost_prefix(
    const char  *url,
    const char **after_host)
{
    static const char *const prefixes[] = {
        "http://127.0.0.1",
        "http://localhost",
        NULL
    };

    if (!url)
    {
        return 0;
    }

    for (int ii = 0; prefixes[ii] != NULL; ii++)
    {
        size_t plen = strlen(prefixes[ii]);
        if (strncasecmp(url, prefixes[ii], plen) == 0)
        {
            *after_host = url + plen;
            return 1;
        }
    }
    return 0;
} // match_localhost_prefix

int is_localhost_origin(
    const char *origin)
{
    const char *rest = NULL;
    if (!match_localhost_prefix(origin, &rest))
    {
        return 0;
    }
    if (*rest == '\0')
    {
        return 1;
    }
    if (*rest != ':')
    {
        return 0;
    }
    rest++;
    if (!isdigit((unsigned char)*rest))
    {
        return 0;
    }
    unsigned long port = 0;
    while (isdigit((unsigned char)*rest))
    {
        port = port * 10UL + (unsigned long)(*rest - '0');
        if (port > 65535UL)
        {
            return 0;
        }
        rest++;
    }
    return (*rest == '\0' && port > 0UL);
} // is_localhost_origin

int is_localhost_referer(
    const char *referer)
{
    const char *rest = NULL;
    if (!match_localhost_prefix(referer, &rest))
    {
        return 0;
    }
    if (*rest == ':')
    {
        rest++;
        if (!isdigit((unsigned char)*rest))
        {
            return 0;
        }
        unsigned long port = 0;
        while (isdigit((unsigned char)*rest))
        {
            port = port * 10UL + (unsigned long)(*rest - '0');
            if (port > 65535UL)
            {
                return 0;
            }
            rest++;
        }
        if (port == 0UL)
        {
            return 0;
        }
    }
    return (*rest == '\0' || *rest == '/' || *rest == '?');
} // is_localhost_referer

void server_set_cors_origin(
    const char *origin)
{
    if (origin && is_localhost_origin(origin))
    {
        snprintf(s_cors_origin, sizeof(s_cors_origin), "%s", origin);
    }
    else
    {
        s_cors_origin[0] = '\0';
    }
} // server_set_cors_origin

const char *server_get_cors_origin(
    void)
{
    return s_cors_origin;
} // server_get_cors_origin

void json_escape_str(
    const char *src,
    char       *dst,
    size_t      dst_size)
{
    if (!dst || dst_size == 0)
    {
        return;
    }
    if (!src)
    {
        dst[0] = '\0';
        return;
    }

    size_t d = 0;
    for (size_t s = 0; src[s] != '\0' && d + 6 < dst_size; s++)
    {
        unsigned char c = (unsigned char)src[s];
        if (c == '"' || c == '\\')
        {
            dst[d++] = '\\';
            dst[d++] = (char)c;
        }
        else if (c == '\n')
        {
            dst[d++] = '\\';
            dst[d++] = 'n';
        }
        else if (c == '\r')
        {
            dst[d++] = '\\';
            dst[d++] = 'r';
        }
        else if (c == '\t')
        {
            dst[d++] = '\\';
            dst[d++] = 't';
        }
        else if (c < 0x20)
        {
            d += (size_t)snprintf(dst + d, dst_size - d, "\\u%04x", (unsigned int)c);
        }
        else
        {
            dst[d++] = (char)c;
        }
    }
    dst[d] = '\0';
} // json_escape_str

static const char *http_status_text(
    int status_code)
{
    switch (status_code)
    {
        case 200:
            return "OK";
        case 204:
            return "No Content";
        case 400:
            return "Bad Request";
        case 403:
            return "Forbidden";
        case 404:
            return "Not Found";
        case 413:
            return "Payload Too Large";
        default:
            return "Internal Server Error";
    }
} // http_status_text

void api_send_response(
    int         client_fd,
    int         status_code,
    const char *content_type,
    const char *data,
    size_t      data_len)
{
    char header[1024];
    char cors_hdr[512] = "";

    if (s_cors_origin[0] != '\0')
    {
        snprintf(
            cors_hdr, sizeof(cors_hdr),
            "Access-Control-Allow-Origin: %s\r\n"
            "Vary: Origin\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type\r\n",
            s_cors_origin);
    }

    int header_len = snprintf(
        header, sizeof(header),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "%s"
        "Connection: close\r\n"
        "\r\n",
        status_code,
        http_status_text(status_code),
        content_type ? content_type : "application/octet-stream",
        data_len,
        cors_hdr);

    if (header_len > 0 && (size_t)header_len < sizeof(header))
    {
        (void)write_all(client_fd, header, (size_t)header_len);
    }
    if (data && data_len > 0)
    {
        (void)write_all(client_fd, data, data_len);
    }
} // api_send_response

void api_send_json(
    int         client_fd,
    int         status_code,
    const char *json_str)
{
    const char *payload = (json_str != NULL) ? json_str : "{}";
    api_send_response(
        client_fd, status_code, "application/json; charset=utf-8", payload, strlen(payload));
} // api_send_json

void url_decode(
    const char *src,
    char       *dst,
    size_t      dst_size)
{
    if (!dst || dst_size == 0)
    {
        return;
    }
    if (!src)
    {
        dst[0] = '\0';
        return;
    }

    size_t d = 0;
    for (size_t s = 0; src[s] != '\0' && d + 1 < dst_size; s++)
    {
        if (src[s] == '%' && src[s + 1] && src[s + 2] &&
            isxdigit((unsigned char)src[s + 1]) && isxdigit((unsigned char)src[s + 2]))
        {
            char hex[3] = { src[s + 1], src[s + 2], '\0' };
            char ch = (char)strtol(hex, NULL, 16);
            if (ch == '\0')
            {
                dst[0] = '\0';
                return;
            }
            dst[d++] = ch;
            s += 2;
        }
        else if (src[s] == '+')
        {
            dst[d++] = ' ';
        }
        else
        {
            dst[d++] = src[s];
        }
    }
    dst[d] = '\0';
} // url_decode

int get_query_param(
    const char *query,
    const char *key,
    char       *out_val,
    size_t      out_size)
{
    if (!query || !key || !out_val || out_size == 0)
    {
        return 0;
    }

    size_t key_len = strlen(key);
    const char *cur = query;

    while (*cur)
    {
        if ((cur == query || *(cur - 1) == '&') &&
            strncmp(cur, key, key_len) == 0 && cur[key_len] == '=')
        {
            const char *val_start = cur + key_len + 1;
            const char *val_end = strchr(val_start, '&');
            size_t val_len = val_end ? (size_t)(val_end - val_start) : strlen(val_start);

            char tmp[2048];
            if (val_len >= sizeof(tmp))
            {
                val_len = sizeof(tmp) - 1;
            }
            memcpy(tmp, val_start, val_len);
            tmp[val_len] = '\0';

            url_decode(tmp, out_val, out_size);
            return 1;
        }
        cur++;
    }
    return 0;
} // get_query_param

static int is_prefix_contained(
    const char *real_base,
    const char *real_target)
{
    size_t base_len = strlen(real_base);
    if (base_len == 1 && real_base[0] == '/')
    {
        return (real_target[0] == '/');
    }
    return (strncmp(real_target, real_base, base_len) == 0 &&
            (real_target[base_len] == '\0' || real_target[base_len] == '/'));
} // is_prefix_contained

int is_safe_subpath(
    const char *base_dir,
    const char *rel_path,
    char       *out_full_path,
    size_t      out_size)
{
    if (!base_dir || !rel_path || !out_full_path || out_size == 0)
    {
        return 0;
    }
    if (rel_path[0] == '\0' || rel_path[0] == '/' || strstr(rel_path, "..") != NULL)
    {
        return 0;
    }
    for (size_t i = 0; rel_path[i] != '\0'; i++)
    {
        if ((unsigned char)rel_path[i] < 0x20)
        {
            return 0;
        }
    }

    char real_base[PATH_MAX];
    if (!realpath(base_dir, real_base))
    {
        return 0;
    }
    size_t blen = strlen(real_base);
    while (blen > 1 && real_base[blen - 1] == '/')
    {
        real_base[--blen] = '\0';
    }

    char candidate[PATH_MAX];
    int cw = snprintf(candidate, sizeof(candidate), "%s/%s", real_base, rel_path);
    if (cw <= 0 || (size_t)cw >= sizeof(candidate))
    {
        return 0;
    }

    char resolved[PATH_MAX];
    if (realpath(candidate, resolved))
    {
        if (!is_prefix_contained(real_base, resolved))
        {
            return 0;
        }
        int w = snprintf(out_full_path, out_size, "%s", resolved);
        return (w > 0 && (size_t)w < out_size);
    }
    if (errno != ENOENT)
    {
        return 0;
    }

    char anc[PATH_MAX];
    snprintf(anc, sizeof(anc), "%s", candidate);
    while (1)
    {
        char *slash = strrchr(anc, '/');
        if (!slash || slash == anc)
        {
            return 0;
        }
        *slash = '\0';
        if (realpath(anc, resolved))
        {
            if (!is_prefix_contained(real_base, resolved))
            {
                return 0;
            }
            const char *suffix = candidate + (slash - anc) + 1;
            int w = snprintf(out_full_path, out_size, "%s/%s", resolved, suffix);
            return (w > 0 && (size_t)w < out_size);
        }
        if (errno != ENOENT)
        {
            return 0;
        }
    }
} // is_safe_subpath

int sanitize_path(
    const char *base_dir,
    const char *rel_path,
    char       *out_full_path,
    size_t      out_size)
{
    return is_safe_subpath(base_dir, rel_path, out_full_path, out_size);
} // sanitize_path

int check_binary_available(
    const ServerConfig *config,
    const char         *bin_name,
    char               *out_path,
    size_t              out_size)
{
    if (!config || !bin_name || bin_name[0] == '\0' ||
        strchr(bin_name, '/') != NULL || strstr(bin_name, "..") != NULL)
    {
        if (out_path && out_size > 0)
        {
            out_path[0] = '\0';
        }
        return 0;
    }

    if (config->server_bin_dir[0] != '\0')
    {
        int w = snprintf(out_path, out_size, "%s/%s", config->server_bin_dir, bin_name);
        if (w > 0 && (size_t)w < out_size && access(out_path, X_OK) == 0)
        {
            return 1;
        }
    }

    int w = snprintf(out_path, out_size, "%s/%s", config->workdir, bin_name);
    if (w > 0 && (size_t)w < out_size && access(out_path, X_OK) == 0)
    {
        return 1;
    }

    const char *path_env = getenv("PATH");
    if (path_env)
    {
        char path_copy[4096];
        snprintf(path_copy, sizeof(path_copy), "%s", path_env);

        char *saveptr = NULL;
        char *dir = strtok_r(path_copy, ":", &saveptr);
        while (dir)
        {
            int pw = snprintf(out_path, out_size, "%s/%s", dir, bin_name);
            if (pw > 0 && (size_t)pw < out_size && access(out_path, X_OK) == 0)
            {
                return 1;
            }
            dir = strtok_r(NULL, ":", &saveptr);
        }
    }

    out_path[0] = '\0';
    return 0;
} // check_binary_available
