// Pan-local translational particles. Swept tile angle fixes initial attitude,
// then a high rotational drag approximation. SI, grams for the mass array.
// Convex separation on 13 axes. Wall half-spaces lie inside the actual
// revolved pan including the rolled foot. Volume follows the thermal solver.
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <immintrin.h>
#include <cstdint>
// Keep chronological heat exchange. Each parcel sees the updated soup
// temperature from the preceding parcel, including the newly landed tip.
extern "C" double advect(int n,double *film,double vx,double vy,double mass,double T){
 for(int i=0;i<n;++i,film+=5){
    film[0]+=.05*vx-.00048*film[1];
    film[1]+=.05*vy+.00048*film[0];
    double e=(T-film[3])*.014;
    film[3]+=e;
    T-=e*film[2]/mass;
 }
 return T;
}
struct V{
 double x,y,z;
 V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
 V operator*(double f)const{return {x*f,y*f,z*f};}
 double dot(V a)const{return x*a.x+y*a.y+z*a.z;}
};
extern "C" void settle(int n,int steps,V *p,V *v,const double *m,const double *scale,
 const double *support,const V *axis,double liquid,double potdv,double spin,
 V *tool,double toolrad,double *reaction,double *up){
 constexpr int K=26,W=32,D=K+W;
 constexpr double dt=.01;
 // A single call has fixed orientations and thermal scales. Share the
 // scaled support distances across iterations, never contacts or impulses.
 thread_local std::vector<V> prev;
 thread_local std::vector<double> rad;
 // Four neighbours per screening group. Mirror centres only while
 // solving the large particles that compare with the whole bed.
 struct alignas(32) Group { double x[4],y[4],z[4],radius[4]; };
 thread_local std::vector<Group> groups;
 groups.resize((n+3)/4);
 thread_local std::vector<int> next;
 thread_local std::vector<std::array<double,K>> span;
 prev.resize(n);rad.resize(n);next.resize(n);span.resize(n);
 std::array<int,12*12*15> cell;
 thread_local std::vector<int> large;
 large.clear();
 int first=n;
 const auto remember=[&](int i){
    Group &g=groups[i/4];
    int l=i%4;
    g.x[l]=p[i].x;g.y[l]=p[i].y;g.z[l]=p[i].z;
 };
 for(int i=0;i<n;i++)if(scale[i]>.05){
    first=std::min(i,first);
    const double *a=support+i*D;
    for(int k=0;k<K;++k)span[i][k]=a[k]*scale[i];
    rad[i]=scale[i]*std::max({a[0],a[1],a[2],a[13],a[14],a[15]});
    if(rad[i]>.0109)large.push_back(i);
    groups[i/4].radius[i%4]=rad[i];
 }else groups[i/4].radius[i%4]=-1.;
 for(int i=n;i<int(groups.size())*4;++i)groups[i/4].radius[i%4]=-1.;
 // Pack the fixed oblique axes once per call. Lane zero through
 // three are in the original SAT order. Ties go to the first axis.
 struct Axes{__m256d x,y,z;};
 Axes axes[3];
 for(int g=0;g<3;++g){
    auto a=axis+1+4*g;
    axes[g]={_mm256_setr_pd(a[0].x,a[1].x,a[2].x,a[3].x),
             _mm256_setr_pd(a[0].y,a[1].y,a[2].y,a[3].y),
             _mm256_setr_pd(a[0].z,a[1].z,a[2].z,a[3].z)};
 }
 auto solve=[&](int i,int j){
    V diff=p[i]-p[j];
    double r=rad[i]+rad[j];
    if(std::max(std::max(fabs(diff.x),fabs(diff.y)),fabs(diff.z))>=r)return false;
    auto a=span[i].data(),b=span[j].data();
    if(diff.x>=a[13]+b[0] || -diff.x>=a[0]+b[13] ||
       diff.y>=a[14]+b[1] || -diff.y>=a[1]+b[14] ||
       diff.z>=a[15]+b[2] || -diff.z>=a[2]+b[15])return false;
    double best=(diff.x>0?a[13]+b[0]:a[0]+b[13])-fabs(diff.x);
    int winner=0;
    auto zero=_mm256_setzero_pd();
    auto x=_mm256_set1_pd(diff.x),y=_mm256_set1_pd(diff.y),z=_mm256_set1_pd(diff.z);
    for(int g=0;g<3;++g){
        int k=1+4*g;
        auto d=(axes[g].x*x+axes[g].y*y)+axes[g].z*z;
        auto forward=_mm256_loadu_pd(a+k+13)+_mm256_loadu_pd(b+k);
        auto back=_mm256_loadu_pd(a+k)+_mm256_loadu_pd(b+k+13);
        auto gap=_mm256_blendv_pd(back+d,forward-d,_mm256_cmp_pd(d,zero,_CMP_GT_OQ));
        if(_mm256_movemask_pd(_mm256_cmp_pd(gap,zero,_CMP_LE_OQ)))return false;
        auto better=_mm256_movemask_pd(_mm256_cmp_pd(gap,_mm256_set1_pd(best),_CMP_LT_OQ));
        if(better){
            alignas(32) double gaps[4];
            _mm256_store_pd(gaps,gap);
            for(int l=0;l<4;++l)if(gaps[l]<best){best=gaps[l];winner=k+l;}
        }
    }
    V normal=axis[winner]*(axis[winner].dot(diff)>0?1.:-1.);
    double w=m[j]/(m[i]+m[j]);
    V dp=normal*(best*.927);
    p[i]=p[i]+dp*w;p[j]=p[j]-dp*(1-w);
    double impulse=dp.z*w*m[i]*.001/dt;
    reaction[1]+=std::abs(impulse);
    up[impulse>0?i:j]+=std::abs(impulse);
    return true;
 };
 for(int k=0;k<steps;k++){
    for(int i=first;i<n;i++)if(scale[i]>.05){
        prev[i]=p[i];
        double wet=std::clamp((liquid-p[i].z+rad[i])/(2*rad[i]),0.,1.);
        double drag=std::min(.8,.045+wet*.28+std::abs(spin)*.022);
        double a=std::clamp(spin*.25,-2.2,2.2);
        v[i].x-=potdv/steps;
        v[i]=v[i]+(V{-a*p[i].y,a*p[i].x,0}-v[i])*drag;
        v[i].z-=9.81*dt*(1.-.966*wet);
        p[i]=p[i]+v[i]*dt;
    }
    for(int it=0;it<4;it++){
        // pack 3 neighbouring y columns of 15 z levels per word.
        // Empty buckets alone are skipped. Preserve x,y,z traversal
        // and the old LIFO chain even if an impulse moves i mid-sweep.
        std::array<uint64_t,144> occupied{};
        cell.fill(-1);
        for(int i=first;i<n;i++)if(scale[i]>.05 && rad[i]<=.0109){
            int a=std::clamp(int(p[i].x/.022+6),1,10),b=std::clamp(int(p[i].y/.022+6),1,10);
            int c=std::clamp(int(p[i].z/.022)+1,1,13),col=a*12+b,slot=col*15+c;
            constexpr uint64_t triple=7ULL|(7ULL<<15)|(7ULL<<30);
            uint64_t mask=triple<<(c-1);
            for(int colx=col-12;colx<=col+12;colx+=12){
                for(uint64_t bits=occupied[colx]&mask;bits;bits&=bits-1){
                    int bucket=(colx-1)*15+__builtin_ctzll(bits);
                    for(int j=cell[bucket];j>=0;j=next[j])solve(i,j);
                }
            }
            if(cell[slot]<0){
                occupied[col+1]|=1ULL<<c;
                occupied[col]|=1ULL<<(15+c);
                occupied[col-1]|=1ULL<<(30+c);
            }
            next[i]=cell[slot];cell[slot]=i;
        }
        if(!large.empty()){
            for(int j=first;j<n;++j)remember(j);
            const auto sign=_mm256_set1_pd(-0.);
            for(int i:large){
                auto R=_mm256_set1_pd(rad[i]);
                auto X=_mm256_set1_pd(p[i].x),Y=_mm256_set1_pd(p[i].y),Z=_mm256_set1_pd(p[i].z);
                for(int h=first/4;h<int(groups.size());++h){
                    const Group &g=groups[h];
                    // Discard only misses against the current centre. A
                    // separating impulse invalidates the rest of the mask.
                    auto candidates=[&](){
                        auto r=R+_mm256_load_pd(g.radius);
                        auto dx=_mm256_andnot_pd(sign,X-_mm256_load_pd(g.x));
                        auto dy=_mm256_andnot_pd(sign,Y-_mm256_load_pd(g.y));
                        auto dz=_mm256_andnot_pd(sign,Z-_mm256_load_pd(g.z));
                        auto d=_mm256_max_pd(dx,_mm256_max_pd(dy,dz));
                        return _mm256_movemask_pd(_mm256_cmp_pd(d,r,_CMP_LT_OQ));
                    };
                    int hits=candidates();
                    while(hits){
                        int lane=__builtin_ctz(hits),j=h*4+lane;
                        hits&=hits-1;
                        if(j<n && scale[j]>.05 && (j<i||rad[j]<=.0109) && solve(i,j)){
                            remember(j);
                            X=_mm256_set1_pd(p[i].x);Y=_mm256_set1_pd(p[i].y);Z=_mm256_set1_pd(p[i].z);
                            if(lane<3)hits=candidates() & (15<<(lane+1));
                        }
                    }
                }
                remember(i);
            }
        }
        for(int i=first;i<n;i++)if(scale[i]>.05){
            auto a=support+i*D;double f=scale[i];V &q=p[i];
            if(toolrad>0 && q.z+rad[i]>tool->z){
                double x=q.x-tool->x,y=q.y-tool->y,r=std::sqrt(x*x+y*y);
                if(r>1.e-7 && r<toolrad+rad[i]*.69){
                    double w=(toolrad+rad[i]*.69-r)*.42;
                    q.x+=x*w/r;q.y+=y*w/r;
                    reaction[2]+=w*m[i]*.001/dt;
                }
            }
            double bottom=a[15]*f, base=0;
            if(q.z-bottom<.122 && q.x*q.x+q.y*q.y>(.101-1.42*rad[i])*(.101-1.42*rad[i])){
                // The 32 support directions bound the complete mesh, including cut surfaces.
                for(int j=K;j<D;j++){
                    double r=q.dot(axis[j])+a[j]*f;
                    double over=r-.1043;
                    if(over>0){q=q-axis[j]*over; reaction[3]+=over*m[i]*.001/dt;}
                }
                double r=0;
                for(int j=K;j<D;j++)r=std::max(r,q.dot(axis[j])+a[j]*f);
                r=r/.99518473+.00005;
                base=std::max(0.,(r-.10185)*.505);
            }
            if(q.z<bottom+base){
                double impulse=(bottom+base-q.z)*m[i]*.001/dt;
                reaction[0]+=impulse;
                up[i]+=impulse;
                q.z=bottom+base;
            }
        }
    }
    for(int i=first;i<n;i++)if(scale[i]>.05){
        v[i]=(p[i]-prev[i])*(1./dt);
        double speed=sqrt(v[i].dot(v[i]));
        if(speed>1.92)v[i]=v[i]*(1.92/speed);
    }
 }
}
