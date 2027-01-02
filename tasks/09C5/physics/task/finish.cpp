// One continuous two-material workspace per piece. Only compare fully evaluated
// float32 outputs. Never discard a small material or pose change.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>

static void seat(const double *p,const double *frame,float *out) {
    const double *r=frame,*centre=r+9;
    double bed=r[12],rim=r[13],rise=r[14],step=r[15],apothem=r[16];
    auto coord=[&](int k) {
        return r[3*k]*p[0]+r[3*k+1]*p[1]+r[3*k+2]*p[2]+centre[k];
    };
    double x=coord(0),y=coord(1),z=coord(2),radius2=x*x+y*y;
    double displacement=0.;
    if (radius2<rim*rim) {
        double height=0.;
        if (radius2>(bed*apothem)*(bed*apothem)) {
            double angle=std::fmod(std::atan2(y,x),step);
            if (angle<0.)angle+=step;
            double rad=std::hypot(x,y)*std::cos(angle-step*.5)/apothem;
            height=std::max(0.,rad-bed)*rise/(rim-bed);
        }
        double gap=z-height,u=(gap-.000012)/.000031;
        double soft=std::max(0.,u);
        if (std::abs(u)<40.)soft+=std::log1p(std::exp(-std::abs(u)));
        displacement=(.000012+.000031*soft)-gap;
    }
    for (int k=0;k<3;++k)out[k]=float(p[k]+displacement*r[6+k]);
}

static int finish(const int *ends,const double *src,const double *params,
                      double *points,double *transmission,const std::uintptr_t *planes,
                      int flags) {
    const double skin[]={.04,-.20,-.18},starch[]={.015,-.04,-.36};
    const double crust[]={-.035,-.34,-.69},edge[]={.30,.53,.57},extinction[]={98.,490.,1150.};
    const int count=ends[2];
    double gel=params[0],brown=params[1],dry=params[2],thickness=params[3];
    double soften=.73*gel+.27*dry;
    const bool albedo=flags&1,reshape=flags&2,film=flags&4,seated=flags&8,geometry=flags&16;
    const double *texture=src+3*count,*coat=texture+3*count,*color=coat+3*count;
    const double *rim=color+3*count,*field=rim+count;
    // Each fresh output plane belongs to a single material island. Keep the
    // high precision workspace contiguous across both islands for reseating.
    if(geometry && seated && reshape) {
        #pragma omp simd
        for(int k=0;k<3*count;++k)
            points[k]=src[k]+texture[k]*soften+coat[k]*thickness;
    }
    if(geometry)for(int group=0;group<2;++group) {
        int start=ends[group],n=ends[group+1]-start;
        float *coords=(float*)planes[6+group];
        if(seated) {
            for(int k=0;k<n;++k)seat(points+3*(k+start),params+4,coords+3*k);
        } else {
            #pragma omp simd
            for(int k=0;k<3*n;++k) {
                int i=k+3*start;
                coords[k]=float(src[i]+texture[i]*soften+coat[i]*thickness);
            }
        }
    }
    if(albedo && film && thickness>0.) {
        for(int n=0;n<count;++n) {
            const double optical=-thickness*(1.+.2*field[n]+.14*rim[n]);
            for(int c=0;c<3;++c)transmission[3*n+c]=std::exp(optical*extinction[c]);
        }
    }
    if(albedo)for(int group=0;group<2;++group) {
        const int begin=ends[group],end=ends[group+1];
        float *result=(float*)planes[4+group];
        #pragma omp simd
        for(int n=begin;n<end;++n){
            const double grain=1.+(.10+.19*dry)*field[n];
            for(int c=0;c<3;++c){
                double pigment=color[3*n+c];
                if(!group)pigment*=1.+brown*skin[c];
                else{
                    pigment*=1.+gel*starch[c];
                    pigment*=1.+brown*crust[c];
                    pigment*=1.-brown*rim[n]*edge[c];
                }
                pigment*=grain;
                if(thickness>0.)pigment*=transmission[3*n+c];
                result[3*(n-begin)+c]=float(std::clamp(pigment,0.,1.));
            }
        }
    }
    int dirty=0;
    for(int attr=0;attr<2;++attr){
        if(!(attr?geometry:albedo))continue;
        for(int j=0;j<2;++j){
            int id=2*attr+j;
            size_t size=3*(ends[j+1]-ends[j])*sizeof(float);
            if((flags&32)||std::memcmp((const void*)planes[4+id],(const void*)planes[id],size))
                dirty|=1<<(attr*2+j);
        }
    }
    return dirty;
}

// Array of owned, nonoverlapping per-root views. Separate output flags.
// No USD, Python or solver calls on the auxiliary threads.
#include <cstdint>
extern "C" void finish_batch(int count,const std::uintptr_t *table,int *flags) {
    int active=0;
    for(int i=0;i<count;++i)active+=flags[2*i]!=0;
    #pragma omp parallel for schedule(static,1) num_threads(3) if(active>=5)
    for(int i=0;i<count;++i) {
        int op=flags[2*i];
        if(!op)continue;
        const auto *v=table+i*13;
        flags[2*i+1]=finish((const int*)v[0],(const double*)v[1],(const double*)v[2],
                            (double*)v[3],(double*)v[4],v+5,op);
    }
}
