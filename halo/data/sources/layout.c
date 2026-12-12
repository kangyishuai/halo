/* Contiguous Arrow layout helpers. Inputs and outputs are separate, bounded arrays. */
#include <stdint.h>
#include <string.h>
#include <limits.h>

int unpack_plain(const uint8_t *src, size_t size, size_t count, int32_t *offsets, uint8_t *values) {
    if (size > INT32_MAX || count > size / 4) return 1;
    size_t pos = 0, used = 0;
    offsets[0] = 0;
    for (size_t i = 0; i < count; ++i) {
        if (size - pos < 4) return 2;
        uint32_t len;
        memcpy(&len, src + pos, sizeof(len));
        pos += 4;
        /* The destination excludes every length prefix, including the ones still to come. */
        size_t reserved = (count - i - 1) * sizeof(uint32_t);
        if (size - pos < reserved || len > size - pos - reserved) return 3;
        if (len != 0) memcpy(values + used, src + pos, len);
        used += len;
        pos += len;
        offsets[i + 1] = (int32_t)used;
    }
    return pos == size ? 0 : 4;
}
