// CUPTI concurrent kernel activity, one unfiltered device timeline.
#include <cupti.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

static FILE *activity, *names;
static std::unordered_map<std::string, uint32_t> ids;
static std::mutex lock;
static size_t dropped;
struct Row {
    uint64_t start, end, node;
    uint32_t name, stream, graph, x, y, z, device, context;
};
static_assert(sizeof(Row) == 56, "record layout");

static void check(CUptiResult status) {
    if (status != CUPTI_SUCCESS) {
        const char *msg = nullptr;
        cuptiGetResultString(status, &msg);
        fprintf(stderr, "CUPTI error: %s\n", msg);
        abort();
    }
}
static void CUPTIAPI request(uint8_t **buf, size_t *size, size_t *max) {
    *size = 4 << 20;
    *buf = static_cast<uint8_t *>(malloc(*size));
    *max = 0;
}
static void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> hold(lock);
    CUpti_Activity *record = nullptr;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buf, valid, &record)) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        auto k = reinterpret_cast<CUpti_ActivityKernel9 *>(record);
        auto ins = ids.emplace(std::string(k->name), ids.size());
        if (ins.second) fprintf(names, "%u\t%s\n", ins.first->second, k->name);
        Row r{k->start, k->end, k->graphNodeId, ins.first->second, k->streamId,
              k->graphId, uint32_t(k->gridX), uint32_t(k->gridY), uint32_t(k->gridZ),
              k->deviceId, k->contextId};
        fwrite(&r, sizeof(r), 1, activity);
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) check(status);
    size_t lost = 0;
    check(cuptiActivityGetNumDroppedRecords(ctx, stream, &lost));
    dropped += lost;
    free(buf);
}
extern "C" void start_trace() {
    activity = fopen("kernels.bin", "wb");
    names = fopen("names.tsv", "w");
    if (!activity || !names) abort();
    check(cuptiActivityRegisterCallbacks(request, complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
}
extern "C" uint64_t now_ns() {
    uint64_t t;
    check(cuptiGetTimestamp(&t));
    return t;
}
extern "C" size_t finish_trace() {
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityFlushAll(0));
    fclose(names);
    fclose(activity);
    return dropped;
}
