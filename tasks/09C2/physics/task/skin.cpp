// Fused evaluation of rack61 Skin.paint on unloaded skins, in double precision.
// The static per-vertex terms are built once from each seeded reference mesh.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cstring>
using std::clamp;
extern "C" void outer(int n,int side,const double *f,const double *s,double *v,float *rgb){
    // s: x,y,z,r,h,spread,damage,crack,melt,brown[6],set[6]
    const double r=s[3],h=s[4],a=s[5],split=s[6],cr=s[7];
    const double *brown=s+9,*set=s+15;
    for(int i=0;i<n;i++,f+=12,v+=3){
        double u=f[2],drag=1.+(.083-.053*a)*f[7];
        v[0]=s[0]+f[0]*r*drag;
        v[1]=s[1]+(f[1]*r+side*split*(.0014+.0018*u))*drag;
        v[2]=s[2]+(u*h+f[8]*((.0044-.00165*a)*f[4]-.00245*cr*f[5])
                 +f[9]*(.0029-.00148*a)*f[7]);
        if (!rgb) continue;
        const int zone=int(f[10]);
        const double dye=(zone==1 ? brown[1]:brown[3]+(brown[0]-brown[3])*f[6])+set[zone]*f[11];
        double g=1+.19*f[3]-.43*cr*f[5]*f[8];
        rgb[0]=clamp(.651*std::exp(-dye*.87)*g,.003,1.);
        rgb[1]=clamp(.392*std::exp(-dye*1.64)*g,.003,1.);
        rgb[2]=clamp(.174*std::exp(-dye*2.42)*g,.003,1.);
        rgb+=3;
    }
}
extern "C" void crumb(int n,int side,int ring,const int *ix,const double *fac,const double *relief,
                      const double *p,const double *s,double *v){
    for(int j=0;j<n;j++,v+=3){
        const double *q=p+3*ix[j%ring];
        v[0]=s[0]+(q[0]-s[0])*fac[j];
        double z=(q[2]-s[2]-.48*s[4])*fac[j]+.48*s[4];
        v[2]=s[2]+z;
        v[1]=j<ring?q[1]:s[1]+(relief[j]*s[3]+side*s[6]*(.0014+.0018*z/s[4]));
    }
}
extern "C" void chips(int n,const double *f,const double *s,double *v,float *rgb){
    for(int j=0;j<n;j++,f+=8,v+=3){
        const double z=f[2]*s[4]+f[5]*(.012-.0012*s[8]);
        v[0]=(f[0]*s[3]+f[3]*.023)+s[0];
        v[1]=(f[1]*s[3]+f[4]*.023+f[6]*s[6]*(.0014+.0018*z/s[4]))+s[1];
        v[2]=std::max(.00022,z)+s[2];
        if (!rgb) continue;
        const double gain=1.-.25*s[8];
        rgb[0]=std::max(.003,.022*gain*f[7]);rgb[1]=std::max(.003,.006*gain*f[7]);rgb[2]=std::max(.003,.0035*gain*f[7]);
        rgb+=3;
    }
}
// Exact nearest vertex on the indicated mesh within the original 3 mm ball.
// An axis-aligned cell list limits work without approximating the distance.
extern "C" void nearest(int n,const double *v,int m,const double *pts,int *indices,double *d){
    constexpr int N=32;
    auto key=[](double x){return clamp(int(std::floor(x/.003))+16,1,30);};
    int head[N*N*N];
    std::fill_n(head,N*N*N,-1);
    std::vector<int> next(n);
    const double *origin=v;
    for(int j=n-1;j>=0;--j){
        const double *p=v+j*3;
        int k=key(p[0]-origin[0])+N*(key(p[1]-origin[1])+N*key(p[2]-origin[2]));
        next[j]=head[k];head[k]=j;
    }
    for(int j=0;j<m;++j,pts+=3){
        int k=key(pts[0]-origin[0])+N*(key(pts[1]-origin[1])+N*key(pts[2]-origin[2]));
        int best=-1;double limit=9.e-6;
        for(int z=-1;z<=1;++z)for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x){
            for(int i=head[k+x+N*(y+z*N)];i>=0;i=next[i]){
                const double *p=v+i*3;
                double a=p[0]-pts[0],b=p[1]-pts[1],c=p[2]-pts[2];
                double q=a*a+b*b+c*c;
                if(q<limit){best=i;limit=q;}
            }
        }
        indices[j]=best;d[j]=best>=0?std::sqrt(limit):-1.;
    }
}

// Per-skin descriptors point into the immutable seeded arrays. Each call owns
// its world-space vertices, also used by the asynchronous temperature recorder.
// Compare at the USD storage precision, without rounding the physical inputs.
extern "C" void evaluate(int count, const uintptr_t *jobs) {
    for (int k=0;k<count;k++,jobs+=8) {
        auto part=reinterpret_cast<const uintptr_t*>(jobs[0]);
        auto s=reinterpret_cast<const double*>(jobs[1]);
        auto xyz=reinterpret_cast<double*>(jobs[2]);
        auto points=reinterpret_cast<float*>(jobs[3]);
        auto colors=reinterpret_cast<float*>(jobs[4]);
        auto dirty=reinterpret_cast<unsigned char*>(jobs[5]);
        const bool force=jobs[6];
        const int tint=jobs[7];
        thread_local std::vector<float> tmp;
        double *shell=nullptr;
        for(int j=0;j<6;j++,part+=5) {
            const int n=int(part[0]),side=j<2?1:-1;
            const double *data=reinterpret_cast<const double*>(part[1]);
            bool shade=(j>=4 ? (tint&2) : (j%2==0 && (tint&1)));
            if(shade) tmp.resize(3*n);
            float *rgb=shade?tmp.data():nullptr;
            if(j>=4) chips(n,data,s,xyz,rgb);
            else if(!(j%2)) {
                shell=xyz;
                outer(n,side,data,s,xyz,rgb);
            } else {
                crumb(n,side,int(part[2]),reinterpret_cast<const int*>(part[3]),
                      data,reinterpret_cast<const double*>(part[4]),shell,s,xyz);
            }
            int flags=force;
            // Test the same float32 USD deltas without a conditional store
            // per coordinate. All three arrays have disjoint allocations.
            int dirty_points=0;
            #pragma omp simd reduction(|:dirty_points)
            for(int q=0;q<3*n;q++) {
                float value=static_cast<float>(xyz[q]);
                dirty_points|=(value!=points[q]);
                points[q]=value;
            }
            flags|=dirty_points;
            if(shade && (force || std::memcmp(colors,rgb,3*n*sizeof(float)))) {
                std::memcpy(colors,rgb,3*n*sizeof(float));
                flags|=2;
            }
            dirty[j]=flags;
            xyz+=3*n; points+=3*n; colors+=3*n;
        }
    }
}

// One GIL release for all visible components in this exposure. Never search
// across an instance boundary or use a previous depth or temperature image.
extern "C" void register_rays(int count,const uintptr_t *jobs,const double *xyz,
                              unsigned char *zones,float *dist) {
    std::vector<int> index;
    std::vector<double> gap;
    for(int k=0;k<count;k++,jobs+=5) {
        const int first=int(jobs[0]),m=int(jobs[1]);
        auto vertices=reinterpret_cast<const double*>(jobs[2]);
        auto region=reinterpret_cast<const unsigned char*>(jobs[4]);
        index.resize(m);gap.resize(m);
        nearest(int(jobs[3]),vertices,m,xyz+3*first,index.data(),gap.data());
        for(int j=0;j<m;j++) {
            dist[first+j]=float(gap[j]);
            zones[first+j]=index[j]<0?0:region[index[j]]+1;
        }
    }
}

// Only the nonslipping branch of the five original support substeps.
// Every crossing, free fall, possible steel contact or slipping case is left
// entirely untouched for the reference solver. No assumed support poses.
extern "C" void bearing(int n,const uintptr_t *a,const double *tools,int *defer) {
    auto pos=(double*)a[0],vel=(double*)a[1],load=(double*)a[2],indent=(double*)a[3];
    auto wire=(double*)a[4];auto r=(const double*)a[5],kg=(const double*)a[6];
    auto site=(const int64_t*)a[7]; auto steel=(const uint8_t*)a[8];
    const double *rack=tools,*dish=tools+3,*blade=tools+6;
    const double dt=.05/5,still[3]={};
    for(int i=0;i<n;i++,pos+=3,vel+=3,load+=7) {
        defer[i]=1;
        if(steel[i] || site[i]<2 || site[i]==5)continue;
        const double x=pos[0]+vel[0]*dt,y=pos[1]+vel[1]*dt,foot=.805*r[i];
        if(std::abs(x-blade[0])<.012+foot && std::abs(y-blade[1])<.027+foot)continue;
        int support=0;
        double z=-1e30;
        const double *sv=still;
        for(int k=0;k<2;k++){
            const double *p=tools+9+6*k;
            if(std::abs(x-p[0])<.153 && std::abs(y-p[1])<.099){
                const double h=p[2]+.0007;
                if(pos[2]>=h-p[5]*dt-.00015 && h>z){support=k+2;sv=p+3;z=h;}
            }
        }
        double dx=x-rack[0],dy=y-rack[1];
        if(std::abs(dx)<.32 && std::abs(dy)<.11 && pos[2]>=rack[2]-.00015) {
            int v=int(std::floor(dx/.011));
            if(v>=-29 && v+1<=29 && std::max(dx-.011*v,.011*(v+1)-dx)<foot+.00135){
                z=rack[2];support=4;sv=still;
            }
        }
        dx=x-dish[0];dy=y-dish[1];
        if(dx*dx+dy*dy<.093*.093 && pos[2]>=dish[2]-.00015){
            z=dish[2];support=6;sv=still;
        }
        if(support!=site[i] || z<.05)continue;
        double free=pos[2]+dt*(vel[2]-9.81*dt);
        double hard=(z-free)*kg[i]/(dt*dt);
        if(!(hard>0))continue;
        double ax=sv[0]-vel[0],ay=sv[1]-vel[1];
        // Conservative test for saturation, avoiding any libm rounding
        // difference at the friction threshold. Otherwise defer this body.
        if(.95*hard*dt<kg[i]*std::max(2e-12,2.*(std::abs(ax)+std::abs(ay))))continue;
        std::fill_n(load,7,0.);
        load[support]=hard;
        vel[0]+=ax;vel[1]+=ay;vel[2]=sv[2];
        pos[0]+=dt*vel[0];pos[1]+=dt*vel[1];pos[2]=z;
        indent[i]=0.;
        if(support==4)wire[i]+=dt;
        defer[i]=0;
    }
}

// Six finite volumes, identical boundary fractions, heat transfer and
// evaporation. Reductions and expm1 stay with NumPy for exact reproducibility.
extern "C" void conduction(int n,const uintptr_t *a,double dt,const double *boundary){
    auto t=(double*)a[0],zone=(double*)a[1],water=(double*)a[2],vap=(double*)a[3];
    const auto frac=(const double*)a[4];const auto inside=(const uint8_t*)a[5];
    auto qsht=(double*)a[6],qst=(double*)a[7],qwr=(double*)a[8],qdi=(double*)a[9],ev=(double*)a[10];
    double capacity[]={3.15,3.15,3.55,3.15,1.87,1.87};
    for(int i=0;i<n;i++,t+=6,zone+=6,water+=6,ev+=6,qsht+=2) {
        auto share=frac+7*i;
        const double air=inside[i]?boundary[0]:22.;
        const double rim=t[0],base=t[1],core=t[2],skin=t[3],choc=t[4],inclusion=t[5];
        qsht[0]=.095*(boundary[1]-base)*share[2];
        qsht[1]=.095*(boundary[2]-base)*share[3];
        qst[i]=.065*(boundary[3]-base)*share[5];
        qwr[i]=.027*(boundary[4]-base)*share[4];
        qdi[i]=.071*(boundary[5]-base)*share[6];
        const double qr=.097*(rim-core),qb=.113*(base-core),qs=.142*(skin-core);
        const double qc=.051*(choc-skin),qi=.035*(choc-inclusion),qj=.17*(inclusion-core);
        double power[]={.069*(air-rim)-qr,qsht[0]+qsht[1]+qst[i]+qwr[i]+qdi[i]+.030*(air-base)-qb,
                        qr+qb+qs+qj,.042*(air-skin)-qs+qc,.018*(air-choc)-qc-qi,qi-qj};
        double sum=0.;
        for(int k=0;k<6;k++){
            double cap=std::max(zone[k],.00001)*capacity[k];
            t[k]+=dt*power[k]/cap;
            ev[k]=std::min(water[k],std::max(t[k]-100.,0.)*cap/2257.);
            zone[k]-=ev[k];water[k]-=ev[k];sum+=ev[k];t[k]-=ev[k]*2257./cap;
        }
        vap[i]+=sum;
    }
}

// Reuse a mesh only if applying the measured translation to every stored
// point reproduces exactly the freshly evaluated coordinates at USD precision.
extern "C" int translated(int n,const float *anchor,const float *fresh,const float *d){
    for(int i=0;i<n;i++,anchor+=3,fresh+=3)
        if(anchor[0]+d[0]!=fresh[0] || anchor[1]+d[1]!=fresh[1] || anchor[2]+d[2]!=fresh[2]) return 0;
    return 1;
}
