// Each thread interpolates eight neighbours at one live surface vertex.
// The single surface producer owns this stream. No barriers on the Kit stream.
#include <cuda_runtime.h>
#include "fields.h"
static_assert(sizeof(SampleField)==56);
__global__ void sample(const float *v,int n,const double *mix,int m,const double *axes,
                       const double *base,int label,int pale,SampleField *out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    v+=3*i;
    const int k=min(8,m);
    double dist[8];
    int ids[8];
    for(int j=0;j<8;j++){dist[j]=1.e60;ids[j]=0;}
    for(int j=0;j<m;j++){
        const double *p=mix+27*j;
        double u=p[0]-v[0],w=p[1]-v[1],h=p[2]-v[2];
        double d=u*u+w*w+h*h;
        if(d>=dist[7])continue;
        int a=7;
        while(a && d<dist[a-1]){
            dist[a]=dist[a-1];ids[a]=ids[a-1];--a;
        }
        dist[a]=d;ids[a]=j;
    }
    for(int j=0;j<k;j++)dist[j]=sqrt(dist[j]);
    evaluate(v,k,ids,dist,mix,axes,base,label,pale,out[i]);
}

#define CHECK(expr) do{cudaError_t e=(expr); if(e!=cudaSuccess)return int(e);}while(false)
extern "C" int sample_gpu(const float *v,int n,const double *mix,int m,const double *axes,
                          const double *base,int label,int pale,SampleField *out){
    static cudaStream_t stream;
    static double *state;
    static float *verts;
    static SampleField *samples;
    constexpr int limit=400000;
    if(m<=0||m>1400||n<=0||n>limit)return -1;
    if(!stream){
        int count=0;CHECK(cudaGetDeviceCount(&count));if(count!=1)return -2;
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CHECK(cudaMalloc(&state,1400*39*sizeof(double)));
        CHECK(cudaMalloc(&verts,limit*3*sizeof(float)));
        CHECK(cudaMalloc(&samples,limit*sizeof(SampleField)));
    }
    double *A=state+27*m,*B=A+9*m;
    CHECK(cudaMemcpyAsync(state,mix,m*27*sizeof(double),cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(verts,v,n*3*sizeof(float),cudaMemcpyHostToDevice,stream));
    if(axes){
        CHECK(cudaMemcpyAsync(A,axes,m*9*sizeof(double),cudaMemcpyHostToDevice,stream));
        CHECK(cudaMemcpyAsync(B,base,m*3*sizeof(double),cudaMemcpyHostToDevice,stream));
    }
    sample<<<(n+127)/128,128,0,stream>>>(verts,n,state,m,axes?A:nullptr,axes?B:nullptr,label,pale,samples);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(out,samples,n*sizeof(SampleField),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    return 0;
}
