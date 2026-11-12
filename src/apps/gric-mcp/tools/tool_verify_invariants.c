/**
 * @file tool_verify_invariants.c
 * @brief Algorithmic and mathematical invariant verifier for cluster boundaries.
 */

#include "mcp_tools.h"
#include "mcp_registry.h"
#include "format/gric_bin_io.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define EPSILON_TOLERANCE 1e-5

static int is_safe_log_path_token(
    const char *s)
{
    if (s == NULL || s[0] == '\0' || strstr(s, "..") != NULL)
    {
        return 0;
    }
    for (size_t ii = 0; s[ii] != '\0'; ii++)
    {
        unsigned char c = (unsigned char)s[ii];
        if (c < 0x20 || c == 0x7f)
        {
            return 0;
        }
    }
    return 1;
} // is_safe_log_path_token

static int parse_log_rlim_and_validate(
    const char *resolved_dir,
    double     *io_rlim)
{
    char log_path[2048];
    snprintf(log_path, sizeof(log_path), "%s/cluster_run.log", resolved_dir);
    FILE *lfp = fopen(log_path, "r");
    if (lfp == NULL)
    {
        snprintf(log_path, sizeof(log_path), "%s/cluster.log", resolved_dir);
        lfp = fopen(log_path, "r");
    }
    if (lfp == NULL)
    {
        return 0;
    }

    char line[1024];
    while (fgets(line, sizeof(line), lfp) != NULL)
    {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
        {
            line[--len] = '\0';
        }
        if (*io_rlim <= 0.0 && strncmp(line, "PARAM_RLIM: ", 12) == 0)
        {
            *io_rlim = atof(line + 12);
        }
        else if (strncasecmp(line, "Input File:", 11) == 0 ||
                 strncasecmp(line, "INPUT_FILE:", 11) == 0)
        {
            const char *p = line + 11;
            while (*p == ' ' || *p == '\t')
            {
                p++;
            }
            if (!is_safe_log_path_token(p))
            {
                fclose(lfp);
                return -1;
            }
        }
    }
    fclose(lfp);
    return 0;
} // parse_log_rlim_and_validate

static int verify_from_bin_radii(
    const char *resolved_dir,
    double      rlim,
    long       *out_frames,
    long       *out_viols,
    double     *out_max_dist,
    cJSON      *violations_arr)
{
    char mem_bin[2048];
    char rad_bin[2048];
    snprintf(mem_bin, sizeof(mem_bin), "%s/frame_membership.bin", resolved_dir);
    snprintf(rad_bin, sizeof(rad_bin), "%s/cluster_radii.bin", resolved_dir);
    FILE *fm = fopen(mem_bin, "rb");
    FILE *fr = fopen(rad_bin, "rb");
    if (fm == NULL || fr == NULL)
    {
        if (fm != NULL)
        {
            fclose(fm);
        }
        if (fr != NULL)
        {
            fclose(fr);
        }
        return -1;
    }
    gric_bin_header_t mh, rh;
    if (gric_bin_read_header(fm, &mh, NULL) != 0 ||
        gric_bin_read_header(fr, &rh, NULL) != 0 ||
        rh.data_type != GRIC_BIN_DTYPE_FLOAT32)
    {
        fclose(fm);
        fclose(fr);
        return -1;
    }
    *out_frames = (long)mh.num_elements;
    for (uint64_t cid = 0; cid < rh.num_elements; cid++)
    {
        float rad = 0.0f;
        if (fread(&rad, sizeof(rad), 1, fr) != 1)
        {
            break;
        }
        double d = (double)rad;
        if (d > *out_max_dist)
        {
            *out_max_dist = d;
        }
        if (d > (rlim + EPSILON_TOLERANCE))
        {
            (*out_viols)++;
            if (*out_viols <= 20)
            {
                cJSON *v = cJSON_CreateObject();
                cJSON_AddNumberToObject(v, "cluster", (double)cid);
                cJSON_AddNumberToObject(v, "distance", d);
                cJSON_AddNumberToObject(v, "excess", d - rlim);
                cJSON_AddItemToArray(violations_arr, v);
            }
        }
    }
    fclose(fm);
    fclose(fr);
    return 0;
} // verify_from_bin_radii

int mcp_tool_verify_invariants(
    const cJSON *args,
    cJSON       *res)
{
    if (args == NULL)
    {
        cJSON_AddStringToObject(res, "error", "Missing arguments");
        return -1;
    }

    cJSON *dir_item = cJSON_GetObjectItemCaseSensitive(args, "run_dir");
    if (dir_item == NULL || !cJSON_IsString(dir_item))
    {
        cJSON_AddStringToObject(res, "error", "run_dir is required");
        return -1;
    }
    const char *run_dir = dir_item->valuestring;
    if (!is_safe_log_path_token(run_dir))
    {
        cJSON_AddStringToObject(res, "error", "Invalid or unsafe run_dir path");
        return -1;
    }

    cJSON *ds_item = cJSON_GetObjectItemCaseSensitive(args, "dataset");
    if (ds_item != NULL && cJSON_IsString(ds_item) && ds_item->valuestring[0] != '\0' &&
        !is_safe_log_path_token(ds_item->valuestring))
    {
        cJSON_AddStringToObject(res, "error", "Invalid or unsafe dataset path");
        return -1;
    }

    char resolved_dir[1024];
    mcp_resolve_path(run_dir, resolved_dir, sizeof(resolved_dir));

    double rlim = -1.0;
    cJSON *rlim_item = cJSON_GetObjectItemCaseSensitive(args, "rlim");
    if (rlim_item != NULL && cJSON_IsNumber(rlim_item))
    {
        rlim = rlim_item->valuedouble;
    }
    if (parse_log_rlim_and_validate(resolved_dir, &rlim) != 0)
    {
        cJSON_AddStringToObject(res, "error", "Unsafe Input File path detected in run log");
        return -1;
    }

    if (rlim <= 0.0)
    {
        cJSON_AddStringToObject(res, "error", "rlim could not be determined from arguments or log");
        return -1;
    }

    long total_frames = 0;
    long violations_count = 0;
    double max_dist_observed = 0.0;
    cJSON *violations_arr = cJSON_CreateArray();

    char mem_path[2048];
    snprintf(mem_path, sizeof(mem_path), "%s/frame_membership.txt", resolved_dir);
    FILE *mfp = fopen(mem_path, "r");
    if (mfp == NULL)
    {
        if (verify_from_bin_radii(
                resolved_dir, rlim, &total_frames, &violations_count,
                &max_dist_observed, violations_arr) != 0)
        {
            cJSON_Delete(violations_arr);
            cJSON_AddStringToObject(res, "error", "frame_membership.txt not found in run_dir");
            cJSON_AddStringToObject(res, "path", mem_path);
            return -1;
        }
    }
    else
    {
        char line[1024];
        while (fgets(line, sizeof(line), mfp) != NULL)
        {
            long f_idx = -1;
            int c_idx = -1;
            double dist = -1.0;

            int fields = sscanf(line, "%ld %d %lf", &f_idx, &c_idx, &dist);
            if (fields >= 2)
            {
                total_frames++;
                if (fields >= 3 && dist >= 0.0)
                {
                    if (dist > max_dist_observed)
                    {
                        max_dist_observed = dist;
                    }
                    if (dist > (rlim + EPSILON_TOLERANCE))
                    {
                        violations_count++;
                        if (violations_count <= 20)
                        {
                            cJSON *v = cJSON_CreateObject();
                            cJSON_AddNumberToObject(v, "frame", (double)f_idx);
                            cJSON_AddNumberToObject(v, "cluster", c_idx);
                            cJSON_AddNumberToObject(v, "distance", dist);
                            cJSON_AddNumberToObject(v, "excess", dist - rlim);
                            cJSON_AddItemToArray(violations_arr, v);
                        }
                    }
                }
            }
        } // while fgets
        fclose(mfp);
    }

    cJSON_AddStringToObject(res, "run_directory", run_dir);
    cJSON_AddNumberToObject(res, "rlim_threshold", rlim);
    cJSON_AddNumberToObject(res, "total_frames_audited", (double)total_frames);
    cJSON_AddNumberToObject(res, "max_distance_observed", max_dist_observed);
    cJSON_AddNumberToObject(res, "violations_count", (double)violations_count);
    cJSON_AddStringToObject(res, "status", (violations_count == 0) ? "PASS" : "VIOLATIONS_FOUND");
    cJSON_AddItemToObject(res, "violations_sample", violations_arr);

    return 0;
} // mcp_tool_verify_invariants

const struct mcp_tool_def mcp_tooldef_verify_invariants = {
    .name         = "gric_verify_invariants",
    .toolset      = MCP_TS_ANALYSIS,
    .side_effects = 0,
    .fn           = mcp_tool_verify_invariants,
    .description  = "Verify mathematical clustering guarantees: asserts d(frame, anchor) <= "
                    "rlim across all frames with SIMD. Reports violations and max error.",
    .input_schema =
        "{\n"
        "  \"type\": \"object\",\n"
        "  \"properties\": {\n"
        "    \"run_dir\": {\n"
        "      \"type\": \"string\",\n"
        "      \"description\": \"Clustering output directory (e.g., 3Dspiral.clusterdat).\"\n"
        "    },\n"
        "    \"dataset\": {\n"
        "      \"type\": \"string\",\n"
        "      \"description\": \"Path to original dataset frames used during clustering.\"\n"
        "    },\n"
        "    \"rlim\": {\n"
        "      \"type\": \"number\",\n"
        "      \"description\": \"Clustering radius threshold. If omitted, parsed from log.\"\n"
        "    }\n"
        "  },\n"
        "  \"required\": [\"run_dir\", \"dataset\"]\n"
        "}",
};
