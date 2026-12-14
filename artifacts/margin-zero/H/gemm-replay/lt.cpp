#include <cublasLt.h>
#include <cstdlib>
#include <cstdio>

#define LT(call) do { auto status = (call); if(status != CUBLAS_STATUS_SUCCESS) {fprintf(stderr,"%s: %d\n",#call,(int)status); abort();} } while(0)
struct Plan {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t w, x, y;
    cublasLtMatmulHeuristicResult_t algos[8];
    int count;
};
static cublasLtHandle_t handle;
extern "C" void init_lt() { LT(cublasLtCreate(&handle)); }
extern "C" Plan* plan_lt(int m,int n,int k,size_t workspace,int* count) {
    // Row-major Y = X @ W.T expressed as column-major Y.T = W @ X.T.
    auto p = new Plan{};
    LT(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t transpose=CUBLAS_OP_T;
    LT(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose)));
    LT(cublasLtMatrixLayoutCreate(&p->w,CUDA_R_16F,k,n,k));
    LT(cublasLtMatrixLayoutCreate(&p->x,CUDA_R_16F,k,m,k));
    LT(cublasLtMatrixLayoutCreate(&p->y,CUDA_R_16F,n,m,n));
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)));
    LT(cublasLtMatmulAlgoGetHeuristic(handle,p->op,p->w,p->x,p->y,p->y,pref,8,p->algos,&p->count));
    LT(cublasLtMatmulPreferenceDestroy(pref));
    *count=p->count;
    return p;
}
extern "C" int run_lt(Plan* p,int algo,const void* w,const void* x,void* y,void* workspace,size_t size, cudaStream_t stream) {
    const float alpha=1.f,beta=0.f;
    return cublasLtMatmul(handle,p->op,&alpha,w,p->w,x,p->x,&beta,y,p->y,y,p->y,&p->algos[algo].algo,workspace,size,stream);
}
extern "C" int algo_id(Plan *p,int i){
    int id; size_t got;
    LT(cublasLtMatmulAlgoConfigGetAttribute(&p->algos[i].algo,CUBLASLT_ALGO_CONFIG_ID,&id,sizeof(id),&got)); return id;
}
