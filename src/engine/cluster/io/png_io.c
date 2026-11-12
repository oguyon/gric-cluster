/**
 * @file png_io.c
 * @brief PNG image file reading and writing interface.
 */

#include "png_io.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_PNG
#include <png.h>

/**
 * write_png_frame_typed() - Encode a 2D float or double buffer as an 8-bit grayscale PNG.
 * @filename:  Output PNG file name.
 * @data:      Pointer to the 2D image data buffer.
 * @is_double: Non-zero if @data holds doubles, 0 if floats.
 * @width:     Width of the image in pixels.
 * @height:    Height of the image in pixels.
 */
void write_png_frame_typed(
    const char *filename,
    const void *data,
    int         is_double,
    long        width,
    long        height)
{
    if (filename == NULL || data == NULL || width <= 0 || height <= 0)
    {
        return;
    }

    FILE *fp = fopen(filename, "wb");
    if (fp == NULL)
    {
        perror("Failed to open PNG output file");
        return;
    }

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (png == NULL)
    {
        fclose(fp);
        return;
    }

    png_infop info = png_create_info_struct(png);
    if (info == NULL)
    {
        png_destroy_write_struct(&png, NULL);
        fclose(fp);
        return;
    }

    unsigned char *volatile row_data = (unsigned char *)malloc((size_t)width);
    png_bytep *volatile row_pointers = (png_bytep *)malloc((size_t)height * sizeof(png_bytep));
    if (row_data == NULL || row_pointers == NULL)
    {
        free(row_data);
        free(row_pointers);
        png_destroy_write_struct(&png, &info);
        fclose(fp);
        return;
    }

    if (setjmp(png_jmpbuf(png)))
    {
        free(row_data);
        free(row_pointers);
        png_destroy_write_struct(&png, &info);
        fclose(fp);
        return;
    }

    png_init_io(png, fp);
    png_set_IHDR(png, info, (png_uint_32)width, (png_uint_32)height, 8, PNG_COLOR_TYPE_GRAY,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    const double *dptr = (const double *)data;
    const float *fptr = (const float *)data;
    for (long y = 0; y < height; y++)
    {
        size_t base = (size_t)y * (size_t)width;
        for (long x = 0; x < width; x++)
        {
            double val = is_double ? dptr[base + (size_t)x] : (double)fptr[base + (size_t)x];
            if (val < 0.0)
            {
                val = 0.0;
            }
            if (val > 255.0)
            {
                val = 255.0;
            }
            row_data[x] = (unsigned char)val;
        }
        row_pointers[y] = row_data;
        png_write_row(png, row_pointers[y]);
    }

    png_write_end(png, NULL);
    png_destroy_write_struct(&png, &info);
    free(row_data);
    free(row_pointers);
    fclose(fp);
}

/**
 * write_png_frame() - Encode a 2D double buffer and write it as a PNG file.
 * @filename: Output PNG file name.
 * @data:     Pointer to the 2D double image buffer.
 * @width:    Width of the image.
 * @height:   Height of the image.
 */
void write_png_frame(
    const char *filename,
    double     *data,
    int         width,
    int         height)
{
    write_png_frame_typed(filename, data, 1, (long)width, (long)height);
}

static void free_png_rows(
    png_bytep *rows,
    int        h)
{
    if (rows == NULL)
    {
        return;
    }
    for (int y = 0; y < h; y++)
    {
        free(rows[y]);
    }
    free(rows);
}

/**
 * read_png_frame() - Decode a PNG file into a 2D double buffer.
 * @filename: Input PNG file name.
 * @width:    Pointer to integer where width will be stored.
 * @height:   Pointer to integer where height will be stored.
 *
 * Return: Pointer to allocated double data buffer, or NULL on error.
 */
double *read_png_frame(
    const char *filename,
    int        *width,
    int        *height)
{
    FILE *fp = fopen(filename, "rb");
    if (fp == NULL)
    {
        perror("Failed to open PNG input file");
        return NULL;
    }

    unsigned char header[8];
    if (fread(header, 1, 8, fp) != 8 || png_sig_cmp(header, 0, 8))
    {
        if (!feof(fp))
        {
            fprintf(stderr, "File %s is not recognized as a PNG file\n", filename);
        }
        fclose(fp);
        return NULL;
    }

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (png == NULL)
    {
        fclose(fp);
        return NULL;
    }

    png_infop info = png_create_info_struct(png);
    if (info == NULL)
    {
        png_destroy_read_struct(&png, NULL, NULL);
        fclose(fp);
        return NULL;
    }

    png_bytep *volatile row_pointers = NULL;
    volatile int alloc_h = 0;

    if (setjmp(png_jmpbuf(png)))
    {
        free_png_rows(row_pointers, alloc_h);
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return NULL;
    }

    png_init_io(png, fp);
    png_set_sig_bytes(png, 8);
    png_read_info(png, info);

    *width = (int)png_get_image_width(png, info);
    *height = (int)png_get_image_height(png, info);
    if (*width <= 0 || *height <= 0)
    {
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return NULL;
    }

    png_byte color_type = png_get_color_type(png, info);
    png_byte bit_depth = png_get_bit_depth(png, info);

    if (bit_depth == 16)
    {
        png_set_strip_16(png);
    }
    if (color_type == PNG_COLOR_TYPE_PALETTE)
    {
        png_set_palette_to_rgb(png);
    }
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
    {
        png_set_expand_gray_1_2_4_to_8(png);
    }
    int has_trns = png_get_valid(png, info, PNG_INFO_tRNS) ? 1 : 0;
    if (has_trns)
    {
        png_set_tRNS_to_alpha(png);
    }
    if ((color_type & PNG_COLOR_MASK_ALPHA) || has_trns)
    {
        png_set_strip_alpha(png);
    }
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_RGB_ALPHA ||
        color_type == PNG_COLOR_TYPE_PALETTE)
    {
        png_set_rgb_to_gray_fixed(png, 1, -1, -1);
    }

    png_read_update_info(png, info);

    size_t rowbytes = png_get_rowbytes(png, info);
    alloc_h = *height;
    row_pointers = (png_bytep *)calloc((size_t)alloc_h, sizeof(png_bytep));
    if (row_pointers == NULL)
    {
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return NULL;
    }
    for (int y = 0; y < alloc_h; y++)
    {
        row_pointers[y] = (png_byte *)malloc(rowbytes);
        if (row_pointers[y] == NULL)
        {
            free_png_rows(row_pointers, alloc_h);
            png_destroy_read_struct(&png, &info, NULL);
            fclose(fp);
            return NULL;
        }
    }

    png_read_image(png, row_pointers);

    double *data = (double *)malloc((size_t)(*width) * (size_t)(*height) * sizeof(double));
    if (data != NULL)
    {
        for (int y = 0; y < *height; y++)
        {
            for (int x = 0; x < *width; x++)
            {
                data[(size_t)y * (size_t)(*width) + (size_t)x] = (double)row_pointers[y][x];
            }
        }
    }

    free_png_rows(row_pointers, alloc_h);
    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);
    return data;
}

#else

void write_png_frame_typed(
    const char *filename,
    const void *data,
    int         is_double,
    long        width,
    long        height)
{
    (void)filename;
    (void)data;
    (void)is_double;
    (void)width;
    (void)height;
    fprintf(stderr, "PNG support not compiled in.\n");
}

void write_png_frame(
    const char *filename,
    double     *data,
    int         width,
    int         height)
{
    write_png_frame_typed(filename, data, 1, (long)width, (long)height);
}

double *read_png_frame(
    const char *filename,
    int        *width,
    int        *height)
{
    (void)filename;
    (void)width;
    (void)height;
    fprintf(stderr, "PNG support not compiled in.\n");
    return NULL;
}

#endif
