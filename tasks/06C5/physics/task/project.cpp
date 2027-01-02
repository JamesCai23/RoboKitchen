// Project current, posed triangles at the centres of 4x4 native pixel footprints.
// (2.5,2.5)+4i. Perspective correct interpolation. Test against live depth in Python.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct V{float x,y,z;};
extern "C" void map_tri(int n,int m,const V* xyz,const int* face,const float* T,int id,
                        const float* P,float* depth,float* heat,int* label,int* tri,int offset){
    thread_local vector<V> p;
    p.resize(n);
    for(int i=0;i<n;i++){
        V v=xyz[i];
        auto dot=[&](int k){return P[k]*v.x+P[k+1]*v.y+P[k+2]*v.z+P[k+3];};
        float z=dot(8);
        if(z<.012f){p[i]={0,0,-1};continue;}
        p[i]={(dot(0)/z-2.5f)*.25f,(dot(4)/z-2.5f)*.25f,1/z};
    }
    for(int j=0;j<m;j++){
        int a=face[j*3],b=face[j*3+1],c=face[j*3+2];
        V A=p[a],B=p[b],C=p[c];
        if(min({A.z,B.z,C.z})<0)continue;
        int r0=max(0,int(ceil(min({A.y,B.y,C.y})))),r1=min(161,int(floor(max({A.y,B.y,C.y}))));
        if(r0>r1)continue;
        int c0=max(0,int(ceil(min({A.x,B.x,C.x})))),c1=min(287,int(floor(max({A.x,B.x,C.x}))));
        if(c0>c1)continue;
        float x=B.x-A.x,y=B.y-A.y,g=C.x-A.x,h=C.y-A.y,det=x*h-y*g;
        if(fabs(det)<1e-10)continue;
        for(int r=r0;r<=r1;r++)for(int l=c0;l<=c1;l++){
            float t=l-A.x,v=r-A.y,u=(t*h-v*g)/det,w=(x*v-y*t)/det,e=1-u-w;
            if(min({u,w,e})<-.00002f)continue;
            e*=A.z;u*=B.z;w*=C.z;
            float z=1/(e+u+w);
            int k=r*288+l;
            if(z>=depth[k])continue;
            depth[k]=z;
            heat[k]=z*(e*T[a]+u*T[b]+w*T[c]);
            label[k]=id;tri[k]=offset+j;
        }
    }
}
