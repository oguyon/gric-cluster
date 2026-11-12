/**
 * @file http_server.c
 * @brief POSIX socket HTTP server implementation for GRIC Simulator desktop mode.
 */

#define _GNU_SOURCE
#include "http_server.h"
#include "api_handlers.h"
#include "cli_colors.h"
#include "server_http_utils.h"
#include "server_job_mgmt.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t s_server_running = 1;
static time_t                s_last_heartbeat_time = 0;
static time_t                s_disconnect_time = 0;
static int                   s_active_client_sessions = 0;
static int                   s_has_received_heartbeat = 0;
static int                   s_auto_shutdown_enabled = 0;
static int                   s_idle_timeout_seconds = 0;

void server_config_init(
    ServerConfig *config)
{
    if (!config)
    {
        return;
    }

    memset(config, 0, sizeof(ServerConfig));
    config->port = 8080;
    snprintf(config->bind_ip, sizeof(config->bind_ip), "127.0.0.1");

    const char *env_port = getenv("GRIC_SERVER_PORT");
    if (env_port && *env_port)
    {
        int p = atoi(env_port);
        if (p > 0 && p < 65536)
        {
            config->port = p;
        }
    }

    if (!getcwd(config->workdir, sizeof(config->workdir)))
    {
        snprintf(config->workdir, sizeof(config->workdir), ".");
    }

    const char *doc_candidates[] = {
        "docs",
        "../docs",
        "../../docs",
        "/usr/local/share/gric/docs",
        NULL
    };

    config->docs_dir[0] = '\0';
    for (int i = 0; doc_candidates[i] != NULL; i++)
    {
        char test_path[PATH_MAX];
        snprintf(test_path, sizeof(test_path), "%s/visual_simulator.html", doc_candidates[i]);
        if (access(test_path, R_OK) == 0)
        {
            char resolved[PATH_MAX];
            if (realpath(doc_candidates[i], resolved))
            {
                snprintf(config->docs_dir, sizeof(config->docs_dir), "%s", resolved);
                break;
            }
        }
    }

    if (config->docs_dir[0] == '\0')
    {
        snprintf(config->docs_dir, sizeof(config->docs_dir), "docs");
    }
} // server_config_init

void server_stop(
    void)
{
    s_server_running = 0;
} // server_stop

void server_record_heartbeat(
    void)
{
    s_last_heartbeat_time = time(NULL);
    s_has_received_heartbeat = 1;
    s_disconnect_time = 0;
    if (s_active_client_sessions <= 0)
    {
        s_active_client_sessions = 1;
    }
} // server_record_heartbeat

void server_client_leave(
    void)
{
    if (s_active_client_sessions > 0)
    {
        s_active_client_sessions--;
    }
    if (s_active_client_sessions <= 0)
    {
        s_disconnect_time = time(NULL);
    }
} // server_client_leave

static const char *get_mime_type(
    const char *path)
{
    const char *dot = strrchr(path, '.');
    if (!dot)
    {
        return "application/octet-stream";
    }
    if (strcasecmp(dot, ".html") == 0 || strcasecmp(dot, ".htm") == 0)
    {
        return "text/html; charset=utf-8";
    }
    if (strcasecmp(dot, ".js") == 0 || strcasecmp(dot, ".mjs") == 0)
    {
        return "application/javascript; charset=utf-8";
    }
    if (strcasecmp(dot, ".css") == 0)
    {
        return "text/css; charset=utf-8";
    }
    if (strcasecmp(dot, ".wasm") == 0)
    {
        return "application/wasm";
    }
    if (strcasecmp(dot, ".json") == 0)
    {
        return "application/json; charset=utf-8";
    }
    if (strcasecmp(dot, ".png") == 0)
    {
        return "image/png";
    }
    if (strcasecmp(dot, ".svg") == 0)
    {
        return "image/svg+xml";
    }
    if (strcasecmp(dot, ".txt") == 0 || strcasecmp(dot, ".csv") == 0 ||
        strcasecmp(dot, ".dat") == 0 || strcasecmp(dot, ".log") == 0)
    {
        return "text/plain; charset=utf-8";
    }
    return "application/octet-stream";
} // get_mime_type

static void serve_static_file(
    int                 client_fd,
    const ServerConfig *config,
    const char         *req_path)
{
    char decoded_path[2048];
    url_decode(req_path, decoded_path, sizeof(decoded_path));
    const char *clean_path = decoded_path;
    if (strcmp(clean_path, "/") == 0 || clean_path[0] == '\0')
    {
        clean_path = "/visual_simulator.html";
    }
    if (strstr(clean_path, "..") != NULL)
    {
        api_send_response(client_fd, 403, "text/plain", "Forbidden", 9);
        return;
    }
    while (clean_path[0] == '/')
    {
        clean_path++;
    }

    char full_path[PATH_MAX];
    if (!is_safe_subpath(config->docs_dir, clean_path, full_path, sizeof(full_path)))
    {
        api_send_response(client_fd, 404, "text/plain", "Not Found", 9);
        return;
    }

    struct stat st;
    if (stat(full_path, &st) != 0 || !S_ISREG(st.st_mode))
    {
        api_send_response(client_fd, 404, "text/plain", "Not Found", 9);
        return;
    }

    FILE *f = fopen(full_path, "rb");
    if (!f)
    {
        api_send_response(client_fd, 500, "text/plain", "Internal Error", 14);
        return;
    }

    const char *cors = server_get_cors_origin();
    char cors_line[200] = "";
    if (cors[0] != '\0')
    {
        snprintf(cors_line, sizeof(cors_line),
                 "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", cors);
    }

    char header[1024];
    int hlen = snprintf(
        header, sizeof(header),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "%s"
        "Cache-Control: no-cache, no-store, must-revalidate\r\n"
        "Pragma: no-cache\r\n"
        "Expires: 0\r\n"
        "Cross-Origin-Opener-Policy: same-origin\r\n"
        "Cross-Origin-Embedder-Policy: require-corp\r\n"
        "Connection: close\r\n"
        "\r\n",
        get_mime_type(full_path), (size_t)st.st_size, cors_line);

    if (hlen > 0 && (size_t)hlen < sizeof(header) &&
        write_all(client_fd, header, (size_t)hlen) == 0)
    {
        char buf[65536];
        size_t nread = 0;
        while ((nread = fread(buf, 1, sizeof(buf), f)) > 0)
        {
            if (write_all(client_fd, buf, nread) != 0)
            {
                break;
            }
        }
    }
    fclose(f);
} // serve_static_file

static void extract_header_value(
    const char *headers_start,
    const char *headers_end,
    const char *header_name,
    char       *out_val,
    size_t      out_size)
{
    out_val[0] = '\0';
    size_t name_len = strlen(header_name);
    const char *cur = headers_start;

    while (cur && cur < headers_end)
    {
        const char *line_end = strstr(cur, "\r\n");
        if (!line_end || line_end > headers_end)
        {
            break;
        }
        if ((size_t)(line_end - cur) > name_len &&
            strncasecmp(cur, header_name, name_len) == 0 && cur[name_len] == ':')
        {
            const char *v = cur + name_len + 1;
            while (v < line_end && (*v == ' ' || *v == '\t'))
            {
                v++;
            }
            size_t vlen = (size_t)(line_end - v);
            while (vlen > 0 && (v[vlen - 1] == ' ' || v[vlen - 1] == '\t'))
            {
                vlen--;
            }
            if (vlen >= out_size)
            {
                vlen = out_size - 1;
            }
            memcpy(out_val, v, vlen);
            out_val[vlen] = '\0';
            return;
        }
        cur = line_end + 2;
    }
} // extract_header_value

static void configure_client_socket(
    int client_fd)
{
    struct timeval tv;
    tv.tv_sec = 15;
    tv.tv_usec = 0;
    setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
} // configure_client_socket

static char *read_full_http_request(
    int     client_fd,
    size_t *out_hdr_len,
    size_t *out_body_len,
    int    *out_err_status)
{
    *out_hdr_len = 0;
    *out_body_len = 0;
    *out_err_status = 0;

    size_t cap = 65536;
    char *buf = (char *)malloc(cap);
    if (!buf)
    {
        *out_err_status = 500;
        return NULL;
    }

    size_t total = 0;
    char *hdr_end = NULL;
    while (!hdr_end)
    {
        if (total + 1 >= cap)
        {
            free(buf);
            *out_err_status = 400;
            return NULL;
        }
        ssize_t r = recv(client_fd, buf + total, cap - 1 - total, 0);
        if (r < 0 && errno == EINTR)
        {
            continue;
        }
        if (r <= 0)
        {
            free(buf);
            if (total > 0)
            {
                *out_err_status = 400;
            }
            return NULL;
        }
        total += (size_t)r;
        buf[total] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
    }

    size_t hdr_len = (size_t)(hdr_end - buf) + 4;
    char cl_str[64];
    extract_header_value(buf, hdr_end, "Content-Length", cl_str, sizeof(cl_str));

    size_t content_len = 0;
    if (cl_str[0] != '\0')
    {
        char *endptr = NULL;
        if (!isdigit((unsigned char)cl_str[0]))
        {
            free(buf);
            *out_err_status = 400;
            return NULL;
        }
        unsigned long long parsed = strtoull(cl_str, &endptr, 10);
        if (!endptr || *endptr != '\0')
        {
            free(buf);
            *out_err_status = 400;
            return NULL;
        }
        if (parsed > 256ULL * 1024ULL * 1024ULL)
        {
            free(buf);
            *out_err_status = 413;
            return NULL;
        }
        content_len = (size_t)parsed;
    }

    size_t expected = hdr_len + content_len;
    if (expected + 1 > cap)
    {
        char *expanded = (char *)realloc(buf, expected + 1);
        if (!expanded)
        {
            free(buf);
            *out_err_status = 500;
            return NULL;
        }
        buf = expanded;
    }

    while (total < expected)
    {
        ssize_t r = recv(client_fd, buf + total, expected - total, 0);
        if (r < 0 && errno == EINTR)
        {
            continue;
        }
        if (r <= 0)
        {
            free(buf);
            *out_err_status = 400;
            return NULL;
        }
        total += (size_t)r;
    }
    buf[total] = '\0';
    *out_hdr_len = hdr_len;
    *out_body_len = content_len;
    return buf;
} // read_full_http_request

static void handle_client_connection(
    int                 client_fd,
    const ServerConfig *config)
{
    server_set_cors_origin(NULL);
    configure_client_socket(client_fd);

    size_t hdr_len = 0;
    size_t body_len = 0;
    int err_status = 0;
    char *req_buf = read_full_http_request(client_fd, &hdr_len, &body_len, &err_status);
    if (!req_buf)
    {
        if (err_status > 0)
        {
            api_send_json(client_fd, err_status, "{\"error\":\"Malformed or truncated request\"}");
        }
        close(client_fd);
        return;
    }
    s_last_heartbeat_time = time(NULL);

    char method[16] = {0};
    char uri[2048] = {0};
    char version[16] = {0};
    if (sscanf(req_buf, "%15s %2047s %15s", method, uri, version) < 2)
    {
        api_send_json(client_fd, 400, "{\"error\":\"Invalid HTTP request line\"}");
        free(req_buf);
        close(client_fd);
        return;
    }

    const char *first_crlf = strstr(req_buf, "\r\n");
    const char *hdr_end = req_buf + hdr_len - 2;
    char origin[256] = "";
    char referer[512] = "";
    if (first_crlf && first_crlf + 2 <= hdr_end)
    {
        extract_header_value(first_crlf + 2, hdr_end, "Origin", origin, sizeof(origin));
        extract_header_value(first_crlf + 2, hdr_end, "Referer", referer, sizeof(referer));
    }
    server_set_cors_origin(origin);

    char path[2048];
    char query[2048] = {0};
    char *qmark = strchr(uri, '?');
    if (qmark)
    {
        size_t plen = (size_t)(qmark - uri);
        if (plen >= sizeof(path))
        {
            plen = sizeof(path) - 1;
        }
        memcpy(path, uri, plen);
        path[plen] = '\0';
        snprintf(query, sizeof(query), "%s", qmark + 1);
    }
    else
    {
        snprintf(path, sizeof(path), "%s", uri);
    }

    if (strcmp(method, "POST") == 0 && strncmp(path, "/api/", 5) == 0)
    {
        if ((origin[0] != '\0' && !is_localhost_origin(origin)) ||
            (referer[0] != '\0' && !is_localhost_referer(referer)))
        {
            api_send_json(client_fd, 403, "{\"error\":\"Forbidden cross-origin request\"}");
            server_set_cors_origin(NULL);
            free(req_buf);
            close(client_fd);
            return;
        }
    }

    const char *body = req_buf + hdr_len;
    if (strncmp(path, "/api/", 5) == 0 || strcmp(method, "OPTIONS") == 0)
    {
        if (handle_api_request(client_fd, config, method, path, query, body, body_len))
        {
            server_set_cors_origin(NULL);
            free(req_buf);
            close(client_fd);
            return;
        }
    }

    serve_static_file(client_fd, config, path);
    server_set_cors_origin(NULL);
    free(req_buf);
    close(client_fd);
} // handle_client_connection

static void print_server_banner(
    const ServerConfig *config)
{
    printf("%s⚡ GRIC Desktop Micro-Server started%s\n", ansi_bold_green, ansi_reset);
    printf("  %sURL:%s          %shttp://%s:%d/visual_simulator.html%s\n",
           ansi_color_cyan, ansi_reset, ansi_bold_cyan,
           config->bind_ip, config->port, ansi_reset);
    printf("  %sWorkspace:%s    %s%s%s\n",
           ansi_color_cyan, ansi_reset, ansi_color_yellow, config->workdir, ansi_reset);
    printf("  %sDocs Dir:%s     %s%s%s\n",
           ansi_color_cyan, ansi_reset, ansi_color_grey, config->docs_dir, ansi_reset);
    printf("  %sEngine Mode:%s  %sDual-Mode (WASM + Native C CLI)%s\n",
           ansi_color_cyan, ansi_reset, ansi_color_magenta, ansi_reset);

    if (config->watch_pid > 0)
    {
        printf("  %sWatch PID:%s    %s%d%s\n",
               ansi_color_cyan, ansi_reset, ansi_color_yellow, (int)config->watch_pid, ansi_reset);
    }
    if (config->idle_timeout > 0)
    {
        printf("  %sIdle Timeout:%s %s%d s%s\n",
               ansi_color_cyan, ansi_reset, ansi_color_yellow, config->idle_timeout, ansi_reset);
    }
    if (config->auto_shutdown)
    {
        printf("  %sAuto Shutdown:%s %sEnabled (on client disconnect)%s\n",
               ansi_color_cyan, ansi_reset, ansi_color_green, ansi_reset);
    }
    printf("\n");
} // print_server_banner

int server_run(
    const ServerConfig *config)
{
    cli_colors_init();
    signal(SIGPIPE, SIG_IGN);

#ifdef SOCK_CLOEXEC
    int server_fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else
    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
#endif
    if (server_fd < 0)
    {
        fprintf(stderr, "%sError: socket() failed: %s%s\n",
                ansi_color_red, strerror(errno), ansi_reset);
        return 1;
    }
#if !defined(SOCK_CLOEXEC) && defined(FD_CLOEXEC)
    fcntl(server_fd, F_SETFD, FD_CLOEXEC);
#endif

    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#ifdef SO_REUSEPORT
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));
#endif

    struct sockaddr_in saddr;
    memset(&saddr, 0, sizeof(saddr));
    saddr.sin_family = AF_INET;
    saddr.sin_port = htons((uint16_t)config->port);
    inet_pton(AF_INET, config->bind_ip, &saddr.sin_addr);

    if (bind(server_fd, (struct sockaddr *)&saddr, sizeof(saddr)) < 0)
    {
        fprintf(stderr, "%sError: bind() failed on %s:%d: %s%s\n",
                ansi_color_red, config->bind_ip, config->port, strerror(errno), ansi_reset);
        close(server_fd);
        return 1;
    }
    if (listen(server_fd, 64) < 0)
    {
        fprintf(stderr, "%sError: listen() failed: %s%s\n",
                ansi_color_red, strerror(errno), ansi_reset);
        close(server_fd);
        return 1;
    }

    print_server_banner(config);
    s_auto_shutdown_enabled = config->auto_shutdown;
    s_idle_timeout_seconds = config->idle_timeout;

    struct pollfd pfd;
    pfd.fd = server_fd;
    pfd.events = POLLIN;

    while (s_server_running)
    {
        server_reap_jobs();

        if (config->watch_pid > 0 && kill(config->watch_pid, 0) == -1 && errno == ESRCH)
        {
            printf("\n%s[gric-server] Watched PID %d terminated. Exiting server.%s\n",
                   ansi_color_yellow, (int)config->watch_pid, ansi_reset);
            s_server_running = 0;
            break;
        }

        if (s_idle_timeout_seconds > 0 && s_has_received_heartbeat &&
            time(NULL) - s_last_heartbeat_time > s_idle_timeout_seconds)
        {
            printf("\n%s[gric-server] Inactivity timeout (%d s without ping). Terminating.%s\n",
                   ansi_color_yellow, s_idle_timeout_seconds, ansi_reset);
            s_server_running = 0;
            break;
        }

        if (s_auto_shutdown_enabled && s_has_received_heartbeat &&
            s_active_client_sessions <= 0 && s_disconnect_time > 0 &&
            time(NULL) - s_disconnect_time >= 5)
        {
            printf("\n%s[gric-server] Sessions disconnected. Terminating server.%s\n",
                   ansi_color_yellow, ansi_reset);
            s_server_running = 0;
            break;
        }

        int ret = poll(&pfd, 1, 250);
        if (ret < 0)
        {
            if (errno == EINTR)
            {
                continue;
            }
            break;
        }
        if (ret > 0 && (pfd.revents & POLLIN))
        {
            struct sockaddr_in caddr;
            socklen_t clen = sizeof(caddr);
#if defined(__linux__) && defined(SOCK_CLOEXEC)
            int client_fd = accept4(server_fd, (struct sockaddr *)&caddr, &clen, SOCK_CLOEXEC);
#else
            int client_fd = accept(server_fd, (struct sockaddr *)&caddr, &clen);
#if defined(FD_CLOEXEC)
            if (client_fd >= 0)
            {
                fcntl(client_fd, F_SETFD, FD_CLOEXEC);
            }
#endif
#endif
            if (client_fd >= 0)
            {
                handle_client_connection(client_fd, config);
            }
        }
    } // while (s_server_running)

    close(server_fd);
    api_handlers_cleanup();
    printf("\n%sGRIC Desktop Micro-Server stopped.%s\n", ansi_color_yellow, ansi_reset);
    return 0;
} // server_run
