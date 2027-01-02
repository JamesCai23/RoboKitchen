// Four original sectors per vector. Same transported frame and all radial film
// terms in double precision before rounding each USD triple once.
#include <immintrin.h>
static inline void four(F3* out,__m256d x,__m256d y,__m256d z){
    __m128 a=_mm256_cvtpd_ps(x),b=_mm256_cvtpd_ps(y),c=_mm256_cvtpd_ps(z);
    __m128 ab=_mm_shuffle_ps(a,b,_MM_SHUFFLE(2,1,2,1));
    __m128 bc=_mm_shuffle_ps(b,c,_MM_SHUFFLE(2,1,2,1));
    auto lo=_mm_unpacklo_ps(a,b), hi=_mm_unpackhi_ps(b,c);
    _mm_storeu_ps(&out->x,_mm_shuffle_ps(lo,_mm_unpacklo_ps(c,a),_MM_SHUFFLE(3,0,1,0)));
    _mm_storeu_ps(&out[1].y,_mm_shuffle_ps(bc,ab,_MM_SHUFFLE(3,1,2,0)));
    _mm_storeu_ps(&out[2].z,_mm_shuffle_ps(_mm_unpackhi_ps(c,a),hi,_MM_SHUFFLE(3,2,3,0)));
}
template<int sides> static inline void ring(V n,V b,V c,double radius,V rgb,double wet,const double *cs,const double *sn,
                        F3 *pos,F3 *normal,F3 *color){
    auto set=[](double x){return _mm256_set1_pd(x);};
    for(int i=0;i<sides;i+=4){
        auto ct=_mm256_loadu_pd(cs+i),st=_mm256_loadu_pd(sn+i);
        auto x=set(n.x)*ct+set(b.x)*st,y=set(n.y)*ct+set(b.y)*st,z=set(n.z)*ct+set(b.z)*st;
        four(pos+i,set(c.x)+x*set(radius),set(c.y)+y*set(radius),set(c.z)+z*set(radius));
        if(normal)four(normal+i,x,y,z);
        if(color){
            auto f=set(wet)*_mm256_min_pd(set(1.),_mm256_max_pd(set(0.),set(.5)-set(.5)*z));
            four(color+i,set(rgb.x)*(set(1.)-set(.082)*f),set(rgb.y)*(set(1.)-set(.24)*f),set(rgb.z)*(set(1.)-set(.26)*f));
        }
    }
}
