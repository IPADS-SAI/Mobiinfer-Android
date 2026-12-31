#pragma once
#include <stdbool.h>
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>

#include "hex-profile.h"

#ifndef HTP_DMA_H
#define HTP_DMA_H
#if __HVX_ARCH__ > 79
typedef uint64_t dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif
#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_STRIDE   0xFFFFu
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
#else
#define DMA_MAX_2D_STRIDE   0x00FFFFFFu
#define DMA_MAX_2D_ROW_SIZE 0x00FFFFFFu
#endif
#define DMA_MAX_NROWS    0xFFFFu
#define DMA_MAX_SIZE_24B 0x00FFFFFFu

typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data;

typedef struct dma_queue_s {
    dma_data ring[256];
    uint32_t head;
    uint32_t tail;
} dma_queue;
typedef dma_queue * dma_queue_t;
typedef int dma_cache_dm;
typedef int dma_cache_fa;

void sim_dma_record(size_t bytes);
void sim_dma_record_src(dma_addr_t src);

static inline dma_data dma_make_data_impl(dma_addr_t dst, dma_addr_t src) {
    dma_data d = { dst, src };
    return d;
}
#define dma_make_data(dst, src) dma_make_data_impl((dma_addr_t) (dst), (dma_addr_t) (src))

static inline bool dma_queue_empty(dma_queue * q) {
    return !q || q->head == q->tail;
}
static inline bool dma_queue_push(dma_queue * q, dma_data d, size_t dst_stride, size_t src_stride, size_t width, size_t height) {
    sim_dma_record_src(d.src);
    const uintptr_t src_ptr = (uintptr_t) (d.src & 0xFFFFFFFFULL);
    const uintptr_t dst_ptr = (uintptr_t) (d.dst & 0xFFFFFFFFULL);
    for (size_t h = 0; h < height; ++h) {
        if (width > 0) {
            memcpy((uint8_t *) dst_ptr + h * dst_stride,
                   (const uint8_t *) src_ptr + h * src_stride,
                   width);
        }
    }
    sim_dma_record(width * height);
    if (q) {
        q->ring[q->tail & 255u] = d;
        q->tail++;
    }
    return true;
}
static inline dma_data dma_queue_pop(dma_queue * q) {
    dma_data d = { 0, 0 };
    if (q && q->head != q->tail) {
        d = q->ring[q->head & 255u];
        q->head++;
    }
    return d;
}
static inline dma_data dma_queue_pop_nowait(dma_queue * q) { return dma_queue_pop(q); }
static inline void dma_queue_flush(dma_queue * q) { if (q) q->head = q->tail; }
#endif

#ifndef HTP_THREAD_H
#define HTP_THREAD_H
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
#endif

#include "work-queue.h"

#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H
typedef void (*hmx_queue_func)(void *);
struct hmx_queue_desc {
    hmx_queue_func func;
    void *         data;
    atomic_uint    done;
};
struct hmx_queue_s { int dummy; };
typedef struct hmx_queue_s * hmx_queue_t;
static inline struct hmx_queue_desc hmx_queue_make_desc(hmx_queue_func func, void * data) {
    struct hmx_queue_desc d = { func, data, 0 };
    return d;
}
bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d);
void hmx_queue_pop(hmx_queue_t q);
void hmx_queue_flush(hmx_queue_t q);
#endif
