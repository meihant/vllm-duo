// CUPTI concurrent kernel activity, one unfiltered device timeline.
#include <cupti.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

static FILE *activity, *names, *transfers, *launch;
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
        if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto c = reinterpret_cast<CUpti_ActivityMemcpy6 *>(record);
            uint64_t r[] = {c->start,c->end,c->copyKind,c->bytes,c->streamId};
            fwrite(r,sizeof(r),1,transfers);
        }
        if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            auto c = reinterpret_cast<CUpti_ActivityMemset4 *>(record);
            uint64_t r[] = {c->start,c->end,100,c->bytes,c->streamId};
            fwrite(r,sizeof(r),1,transfers);
        }
        if (record->kind == CUPTI_ACTIVITY_KIND_DRIVER) {
            auto api = reinterpret_cast<CUpti_ActivityAPI *>(record);
            if (api->cbid==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
                api->cbid==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx ||
                api->cbid==CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
                api->cbid==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz ||
                api->cbid==CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) {
                uint64_t r[] = {api->start,api->end,api->cbid,api->threadId};
                fwrite(r,sizeof(r),1,launch);
            }
        }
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
static CUpti_ActivityKind kinds[]={CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET,CUPTI_ACTIVITY_KIND_DRIVER};
extern "C" void start_trace() {
    activity = fopen("kernels.bin", "wb");
    names = fopen("names.tsv", "w");
    transfers = fopen("transfers.bin","wb");
    launch = fopen("launch.bin","wb");
    if (!activity || !names || !transfers || !launch) abort();
    check(cuptiActivityRegisterCallbacks(request, complete));
}
extern "C" void resume_trace() {
    for (auto k:kinds) check(cuptiActivityEnable(k));
}
extern "C" void pause_trace() {
    for (auto k:kinds) check(cuptiActivityDisable(k));
    check(cuptiActivityFlushAll(0));
    fflush(activity);fflush(names);fflush(transfers);fflush(launch);
}
extern "C" uint64_t now_ns() {
    uint64_t t;
    check(cuptiGetTimestamp(&t));
    return t;
}
extern "C" size_t finish_trace() {
    fclose(names);fclose(activity);fclose(transfers);fclose(launch);
    return dropped;
}
