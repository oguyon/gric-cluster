/**
 * @file server_http_utils.h
 * @brief HTTP helper functions, URL decoding, query parsing, and binary discovery.
 */

#ifndef SERVER_HTTP_UTILS_H
#define SERVER_HTTP_UTILS_H

#include "http_server.h"
#include <stddef.h>

/**
 * write_all() - Write all bytes to a socket descriptor without partial short writes.
 * @fd:  Socket file descriptor.
 * @buf: Source byte buffer.
 * @len: Number of bytes to write.
 *
 * Return: 0 on full write, -1 on error.
 */
int write_all(
    int         fd,
    const void *buf,
    size_t      len);

/**
 * server_set_cors_origin() - Set validated localhost Origin for current HTTP response.
 * @origin: Validated Origin header value, or NULL/empty to omit CORS allow header.
 */
void server_set_cors_origin(
    const char *origin);

/**
 * server_get_cors_origin() - Return validated localhost Origin for current request.
 *
 * Return: Validated Origin string (empty string if none).
 */
const char *server_get_cors_origin(
    void);

/**
 * is_localhost_origin() - Check if an Origin header is http://127.0.0.1 or http://localhost.
 * @origin: Origin header string.
 *
 * Return: 1 if valid localhost origin, 0 otherwise.
 */
int is_localhost_origin(
    const char *origin);

/**
 * is_localhost_referer() - Check if a Referer URL targets 127.0.0.1 or localhost.
 * @referer: Referer header string.
 *
 * Return: 1 if valid localhost referer, 0 otherwise.
 */
int is_localhost_referer(
    const char *referer);

/**
 * json_escape_str() - Escape arbitrary C string for safe inclusion inside JSON quotes.
 * @src:      Source null-terminated string.
 * @dst:      Destination buffer.
 * @dst_size: Destination buffer capacity in bytes.
 */
void json_escape_str(
    const char *src,
    char       *dst,
    size_t      dst_size);

/**
 * api_send_response() - Send raw HTTP response with headers to client socket.
 * @client_fd:    Client socket file descriptor.
 * @status_code:  HTTP status code (e.g., 200, 403, 404, 500).
 * @content_type: MIME content type header string.
 * @data:         Payload buffer.
 * @data_len:     Payload length in bytes.
 */
void api_send_response(
    int         client_fd,
    int         status_code,
    const char *content_type,
    const char *data,
    size_t      data_len);

/**
 * api_send_json() - Send JSON response with application/json header.
 * @client_fd:   Client socket file descriptor.
 * @status_code: HTTP status code.
 * @json_str:    Null-terminated JSON payload string.
 */
void api_send_json(
    int         client_fd,
    int         status_code,
    const char *json_str);

/**
 * url_decode() - Decode percent-encoded URL string to destination buffer.
 * @src:      Encoded source string.
 * @dst:      Destination buffer for decoded string.
 * @dst_size: Size of destination buffer in bytes.
 */
void url_decode(
    const char *src,
    char       *dst,
    size_t      dst_size);

/**
 * get_query_param() - Extract value of query string parameter by key.
 * @query:    Raw query string (after '?').
 * @key:      Key name to search for.
 * @out_val:  Buffer to store decoded parameter value.
 * @out_size: Destination buffer capacity in bytes.
 *
 * Return: 1 if found and extracted, 0 if not found.
 */
int get_query_param(
    const char *query,
    const char *key,
    char       *out_val,
    size_t      out_size);

/**
 * is_safe_subpath() - Enforce realpath() prefix containment within base_dir.
 * @base_dir:      Allowed root directory.
 * @rel_path:      Relative path requested by client.
 * @out_full_path: Buffer for sanitized resolved path.
 * @out_size:      Buffer capacity in bytes.
 *
 * Return: 1 if valid and contained within base_dir, 0 if traversal/symlink escape.
 */
int is_safe_subpath(
    const char *base_dir,
    const char *rel_path,
    char       *out_full_path,
    size_t      out_size);

/**
 * sanitize_path() - Alias for is_safe_subpath() enforcing realpath containment.
 * @base_dir:      Allowed root directory.
 * @rel_path:      Relative path requested by client.
 * @out_full_path: Buffer for sanitized resolved path.
 * @out_size:      Buffer capacity in bytes.
 *
 * Return: 1 if valid and safe within base_dir, 0 otherwise.
 */
int sanitize_path(
    const char *base_dir,
    const char *rel_path,
    char       *out_full_path,
    size_t      out_size);

/**
 * check_binary_available() - Locate executable binary in known system and build paths.
 * @config:   Server configuration with search paths.
 * @bin_name: Executable binary name (e.g. "gric-cluster").
 * @out_path: Buffer to store resolved absolute path.
 * @out_size: Buffer capacity in bytes.
 *
 * Return: 1 if found and executable, 0 otherwise.
 */
int check_binary_available(
    const ServerConfig *config,
    const char         *bin_name,
    char               *out_path,
    size_t              out_size);

#endif /* SERVER_HTTP_UTILS_H */
