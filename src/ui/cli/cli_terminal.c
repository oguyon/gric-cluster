/**
 * @file cli_terminal.c
 * @brief Implementation of terminal dimension detection and pager launching.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "cli_terminal.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int cli_get_terminal_width(
    void)
{
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
    {
        return ws.ws_col;
    }
    if (ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
    {
        return ws.ws_col;
    }
    if (ioctl(STDIN_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
    {
        return ws.ws_col;
    }
    const char *env = getenv("COLUMNS");
    if (env != NULL)
    {
        int c = atoi(env);
        if (c > 0)
        {
            return c;
        }
    }
    return 80;
} // cli_get_terminal_width

int cli_get_terminal_height(
    void)
{
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0)
    {
        return ws.ws_row;
    }
    if (ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0)
    {
        return ws.ws_row;
    }
    if (ioctl(STDIN_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0)
    {
        return ws.ws_row;
    }
    const char *env = getenv("LINES");
    if (env != NULL)
    {
        int r = atoi(env);
        if (r > 0)
        {
            return r;
        }
    }
    return 24;
} // cli_get_terminal_height

static int pager_bin_exists(
    const char *pager_cmd)
{
    char bin[256];
    size_t blen = 0;
    while (*pager_cmd == ' ' || *pager_cmd == '\t')
    {
        pager_cmd++;
    }
    while (pager_cmd[blen] != '\0' && pager_cmd[blen] != ' ' &&
           pager_cmd[blen] != '\t' && blen + 1 < sizeof(bin))
    {
        bin[blen] = pager_cmd[blen];
        blen++;
    }
    bin[blen] = '\0';
    if (blen == 0)
    {
        return 0;
    }
    if (strchr(bin, '/') != NULL)
    {
        return (access(bin, X_OK) == 0);
    }
    const char *path_env = getenv("PATH");
    if (path_env == NULL)
    {
        path_env = "/usr/bin:/bin:/usr/local/bin";
    }
    const char *p = path_env;
    while (*p != '\0')
    {
        const char *colon = strchr(p, ':');
        size_t dlen = colon ? (size_t)(colon - p) : strlen(p);
        char full[1024];
        if (dlen > 0 && dlen + 1 + blen + 1 <= sizeof(full))
        {
            snprintf(full, sizeof(full), "%.*s/%s", (int)dlen, p, bin);
            if (access(full, X_OK) == 0)
            {
                return 1;
            }
        }
        if (colon == NULL)
        {
            break;
        }
        p = colon + 1;
    }
    return 0;
} // pager_bin_exists

void cli_print_pager(
    const char *content)
{
    if (content == NULL)
    {
        return;
    }
    int use_pager = 0;
    if (isatty(STDOUT_FILENO))
    {
        int height = cli_get_terminal_height();
        int lines = 0;
        const char *p = content;
        while (*p != '\0')
        {
            if (*p == '\n')
            {
                lines++;
            }
            p++;
        }
        if (lines > height)
        {
            use_pager = 1;
        }
    }

    if (use_pager)
    {
        const char *pager_cmd = getenv("PAGER");
        if (pager_cmd == NULL || pager_cmd[0] == '\0')
        {
            pager_cmd = "less -RF";
        }
        if (pager_bin_exists(pager_cmd))
        {
            void (*old_sig)(int) = signal(SIGPIPE, SIG_IGN);
            FILE *pager = popen(pager_cmd, "w");
            if (pager != NULL)
            {
                size_t clen = strlen(content);
                (void)fwrite(content, 1, clen, pager);
                (void)fflush(pager);
                int st = pclose(pager);
                signal(SIGPIPE, old_sig);
                if (st != -1 && !(WIFEXITED(st) && WEXITSTATUS(st) == 127))
                {
                    return;
                }
            }
            else
            {
                signal(SIGPIPE, old_sig);
            }
        }
    }
    fputs(content, stdout);
    fflush(stdout);
} // cli_print_pager
