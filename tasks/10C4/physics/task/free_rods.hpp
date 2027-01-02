// Four independent, unpinned strands sharing a 5-sweep iteration count.
// The four strands keep separate support elements. A wet fork pin or any
// curved plate in a group automatically uses the general solver instead.
#include <immintrin.h>
#pragma GCC push_options
#pragma GCC target("avx2")
namespace FreeRods {
using Q=__m256d;
struct P {
    Q x,y,z;
    P operator+(P p)const{return {x+p.x,y+p.y,z+p.z};}
    P operator-(P p)const{return {x-p.x,y-p.y,z-p.z};}
    P operator*(Q w)const{return {x*w,y*w,z*w};}
};
inline Q pack(const double*p,int stride){return _mm256_setr_pd(*p,p[stride],p[2*stride],p[3*stride]);}
inline Q vec(double x){return _mm256_set1_pd(x);}
inline int mask(Q x){return _mm256_movemask_pd(x);}
inline Q greater(Q x,Q y){return _mm256_cmp_pd(x,y,_CMP_GT_OQ);}
inline Q blend(Q from,Q to,Q where){return _mm256_blendv_pd(from,to,where);}
template<class Impulses>
__attribute__((noinline)) void advance(V* x,const double* env,const double* sine,double hydration,double base,double l,double rad,double scale,Impulses& impulses){
    P p[N];
    Q coeff[N];
    const Q ax=pack(env,10),ay=pack(env+1,10),diam=pack(env+3,10);
    const Q bottom=pack(env+2,10)+vec(rad),top=pack(env+2,10)+pack(env+4,10);
    const Q xmax=diam-vec(rad),sides=greater(diam,vec(0));
    for(int i=0;i<N;i++){
        p[i]={pack(&x[i].x,3*N),pack(&x[i].y,3*N),pack(&x[i].z,3*N)};
        coeff[i]=vec(base)*(vec(1.)+vec(.24*hydration)*pack(sine+i,N));
    }
    for(int it=0;it<5;it++){
        for(int j=1;j<N-1;j++){
            P b=(p[j-1]+p[j+1]-p[j]*vec(2.))*coeff[j];
            p[j]=p[j]+b;
            p[j-1]=p[j-1]-b*vec(.5);
            p[j+1]=p[j+1]-b*vec(.5);
        }
        for(int m=1;m<N;m++){
            int j=(it%2)?N-m:m;
            P d=p[j]-p[j-1];
            Q n2=d.x*d.x+d.y*d.y+d.z*d.z;
            P f=d*(vec(.5)-vec(.5*l)/_mm256_sqrt_pd(vec(1.e-17)+n2));
            p[j]=p[j]-f;
            p[j-1]=p[j-1]+f;
        }
        double force[4][N];int hit[4]={};
        for(int j=0;j<N;j++){
            P &v=p[j];
            Q dx=v.x-ax,dy=v.y-ay,dist=_mm256_sqrt_pd(dx*dx+dy*dy);
            Q edge=_mm256_and_pd(sides,_mm256_and_pd(greater(top,v.z),greater(dist,xmax)));
            if(mask(edge)){
                Q ratio=xmax/blend(vec(1.),dist,edge);
                v.x=blend(v.x,ax+dx*ratio,edge);
                v.y=blend(v.y,ay+dy*ratio,edge);
            }
            Q push=greater(bottom,v.z);
            unsigned bits=mask(push);
            if(bits){
                Q contact=(bottom-v.z)*vec(scale);
                while(bits){
                    int u=__builtin_ctz(bits);
                    force[u][hit[u]++]=contact[u];
                    bits&=bits-1;
                }
                v.z=blend(v.z,bottom,push);
            }
        }
        for(int u=0;u<4;u++)for(int j=0;j<hit[u];j++)impulses.normal[it].push_back(force[u][j]);
    }
    for(int j=0;j<N;j++){
        for(int u=0;u<4;u++)x[j+u*N]={p[j].x[u],p[j].y[u],p[j].z[u]};
    }
}
}
#pragma GCC pop_options
