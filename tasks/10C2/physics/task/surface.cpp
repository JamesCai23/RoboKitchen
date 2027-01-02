// Native image-plane depth gates perspective-correct interpolated surface temperatures.
// Coordinates are millimetres in the physical camera frame. Thermal cell (u,v)
// samples the actual RGB/depth pixel at (4u+2,4v+2).
#include <algorithm>
#include <cmath>
#include <vector>
struct Vertex { float x,y,d,t; };
extern "C" void draw(int n,int nf,int id,const float *p,const int *f,const float *temp,
        const float *view,const float *depth,float *z,float *out,int *ids) {
    std::vector<Vertex> proj(n);
    for(int i=0;i<n;++i){
        float x=p[i*3]-view[0],y=p[i*3+1]-view[1],w=p[i*3+2]-view[2];
        auto dot=[&](int j){return x*view[j]+y*view[j+1]+w*view[j+2];};
        float d=dot(9);
        proj[i]={143.875f+view[12]*dot(3)/d,80.875f-view[12]*dot(6)/d,d,temp[i]};
    }
    for(int k=0;k<nf;++k,f+=3){
        auto a=proj[f[0]], b=proj[f[1]], c=proj[f[2]];
        if(std::min({a.d,b.d,c.d})<6) continue;
        int x0=std::max(0,(int)std::ceil(std::min({a.x,b.x,c.x})));
        int x1=std::min(287,(int)std::floor(std::max({a.x,b.x,c.x})));
        int y0=std::max(0,(int)std::ceil(std::min({a.y,b.y,c.y})));
        int y1=std::min(161,(int)std::floor(std::max({a.y,b.y,c.y})));
        if(x1<x0 || y1<y0)continue;
        float det=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
        if(std::abs(det)<1.e-7f)continue;
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x) {
            int j=y*288+x;
            float u=((b.y-c.y)*(x-c.x)+(c.x-b.x)*(y-c.y))/det;
            float v=((c.y-a.y)*(x-c.x)+(a.x-c.x)*(y-c.y))/det;
            float w=1-u-v;
            if(std::min({u,v,w})<-.00001f)continue;
            u/=a.d;v/=b.d;w/=c.d;
            float d=1/(u+v+w);
            if(d>=z[j] || !(std::abs(depth[j]*1000-d)<.55f+.003f*d))continue;
            z[j]=d;
            out[j]=d*(u*a.t+v*b.t+w*c.t);
            ids[j]=id;
        }
    }
}



// The oven integrates the same four control volumes and 50 ms material
// steps as Solver.cook. Only the loop over repeated free heat steps is fused.
extern "C" double oven_steps(int n, int shut, int inside, int cold, double dial, double* boundary,
 const double* mass, double* t, double* mw, const double* area, double* glaze, double* losses,
 double* sets, double* expansion, double* brown,const double* coverage,const double* on) {
    double &oven=boundary[0],&tray=boundary[1],steam=0.;
    constexpr double rate[4]={.00045,0,.00058,.00038}, cap[4]={.12,.53,.20,.15};
    constexpr double conduct[4]={.079,0,.148,.083},coeff[4]={.194,0,.245,.34};
    for(int k=0;k<n;k++){
        oven+=.05*(shut?(21+199*dial-oven)/29:(58-oven)/11);
        double air=inside?oven:21.;
        double back=0.,ds=0.;
        for(int i=0;i<8;i++){
            double* p=t+i*4;
            double h[4],flux=0.,lost=0.;
            for(int j=0;j<4;j++){
                double env=on[i]?(j==3?tray:air):21.;
                h[j]=area[i]*coeff[j]*((j==3&&!on[i])?.3:1.)*(env-p[j]);
                if(on[i]&&j==3)back+=h[j];
                double q=(p[j]-p[1])*conduct[j]*area[i];
                h[j]-=q;flux+=q;
            }
            h[1]+=flux;
            for(int j=0;j<4;j++){
                auto& water=mw[i*4+j];
                double r=j==1?std::max(0.,p[j]-96)*.0042:std::max(0.,p[j]-79)*rate[j];
                double u=std::min(water,r*.05);
                water-=u;lost+=u;
                p[j]+=(h[j]*.05-u*2260)/(mass[i]*cap[j]*2.65);
            }
            losses[i]+=lost;ds+=lost;
            sets[i]+=(1-sets[i])*std::max(0.,p[1]-58)*.000035;
            expansion[i]+=(1-expansion[i])*std::max(0.,p[1]-32)*.000022*(1-.83*sets[i]);
            brown[i]+=(1-brown[i])*std::max(0.,p[0]-123)*.0000049*(.2+.8*coverage[i]);
            glaze[i]+=(1-glaze[i])*std::max(0.,p[0]-65)*.00002*coverage[i];
        }
        steam+=ds*.6;
        tray+=((air-tray)*(inside?10.:(cold?18.:2.6))-back)*.05/(560*.88);
    }
    return steam;
}

extern "C" void extrema(int n,const float *p,float *out) {
    for(int j=0;j<3;j++)out[j]=out[j+3]=p[j];
    for(int i=1;i<n;i++)for(int j=0;j<3;j++){
        out[j]=std::min(out[j],p[3*i+j]);
        out[j+3]=std::max(out[j+3],p[3*i+j]);
    }
}
inline double clamp(double u,double lo=0.,double hi=1.){return std::min(hi,std::max(lo,u));}
inline double blend(double a,double b,double k){return a*(1-k)+b*k;}
inline double grain(const double *noise,double x,double y) {
    int i=std::floor(x),j=std::floor(y);
    double s=x-i,t=y-j;
    i=(i+93)%93;j=(j+93)%93;
    int u=(i+1)%93,v=(j+1)%93;
    return blend(blend(noise[93*j+i],noise[93*j+u],s),blend(noise[93*v+i],noise[93*v+u],s),t);
}
// A material coordinate is stored once. Current rise, tearing, position,
// colour and the four thermal nodes are sampled independently on every call.
extern "C" void shell(int part,int n,const double *a,const double *s,const double *noise,
                     float *p,float *c,float *T){
    const double rise=s[0],r=s[1],h=s[2],set=s[3],gold=s[4],wash=s[5];
    const double *temp=s+6,*origin=s+10,co=s[13],si=s[14],pivot=s[15];
    constexpr double raw[]={.815,.618,.335},dry[]={.938,.757,.473},tan[]={.49,.176,.041};
    constexpr double egg[]={.98,.648,.245},baked[]={.516,.142,.022},crumb[]={.964,.788,.485},sole[]={.641,.407,.216};
    for(int i=0;i<n;i++,p+=3,c+=3,a+=13){
        double rad=r+rise*a[2];
        double x=rad*a[0],y=rad*a[1],z=h*a[3]+rise*a[4];
        if(part==0){
            double w=a[3],k=clamp((std::abs(w-.46)-.32)*3.55,0,.88)*gold;
            double shade=(1+rise*(a[5]-1))*a[6];
            for(int j=0;j<3;j++)c[j]=clamp(blend(blend(raw[j],dry[j],set),tan[j],k)*shade,.001);
            T[i]=temp[2]+(temp[0]-temp[2])*a[7]+(temp[3]-temp[2])*a[8];
            x+=a[9]+a[11]*rise*a[0];y+=a[10]+a[11]*rise*a[1];
        } else if(part==1){
            for(int j=0;j<3;j++)c[j]=sole[j];
            T[i]=temp[3];
        } else if(part==2){
            double k=clamp(gold*(.95+.27*a[5])),shade=.979+rise*(.055*a[5]-.27*a[6]);
            for(int j=0;j<3;j++)c[j]=clamp(blend(blend(raw[j],egg[j],wash*.68),baked[j],k)*shade,.001);
            T[i]=temp[0]+a[5]*rise*1.46;
        } else {
            double shade=.993+.068*grain(noise,x/.89,y/.89)+a[5];
            for(int j=0;j<3;j++)c[j]=clamp(crumb[j]*shade,.001);
            T[i]=temp[1]+(temp[2]-temp[1])*a[6];
        }
        z+=a[12];
        z-=pivot;
        p[0]=origin[0]+x*co+z*si;p[1]=origin[1]+y;p[2]=origin[2]-x*si+z*co;
    }
}

// When only the temperature field changed, the geometry and albedo remain
// exact. Apply the same temperature terms at all vertices from live readings.
extern "C" void refresh_temperature(int part,int n,const double *a,const double *s,float *T){
    const double rise=s[0], *temp=s+6;
    for(int i=0;i<n;i++,a+=13){
        if(part==0) T[i]=temp[2]+(temp[0]-temp[2])*a[7]+(temp[3]-temp[2])*a[8];
        else if(part==1) T[i]=temp[3];
        else if(part==2) T[i]=temp[0]+a[5]*rise*1.46;
        else T[i]=temp[1]+(temp[2]-temp[1])*a[6];
    }
}

static inline double interp97(const double *a,double u,double v) {
    double x=(u+1)*48,y=(v+1)*48;
    int i=x,j=y,I=(i+1)%97,J=(j+1)%97;
    return blend(blend(a[j*97+i],a[j*97+I],x-i),blend(a[J*97+i],a[J*97+I],x-i),y-j);
}
static inline double inv(double x,double y) {
    double v=2+x*x-y*y;
    return clamp(std::copysign(std::sqrt(std::max(0.,.5*(v-std::sqrt(std::max(0.,v*v-8*x*x))))),x),-1,1);
}
extern "C" void cut_floor(double r0,double rise,int upper,double limit,
          const double* warp,const double* section,double* out){
    for(int j=-43;j<=43;j++)for(int i=-43;i<=43;i++){
        double r=r0,u,v,x=(upper?-i:i)*.625,y=j*.625;
        for(int k=0;k<3;k++){
            u=inv(x/r,y/r);v=inv(y/r,x/r);
            r=r0+interp97(warp,u,v)*rise;
        }
        double h=interp97(section,u,v);
        *out++=upper?limit-h:h;
    }
}
// Only triangles with three occupied samples. Keep the original order,
// compact to sorted live indices, emit smooth area-weighted normals.
extern "C" int compact(int group,int nf,int n,const int* faces,const unsigned char* active,
                  const double* melt,int* keep,int* dst,int* count) {
    std::vector<int> remap(n,-1);
    int used=0;
    for(int i=0;i<nf;i++,faces+=3){
        int a=faces[0],b=faces[1],c=faces[2];
        if(!(active[a]&&active[b]&&active[c]))continue;
        if(group&&(((melt[a]+melt[b]+melt[c])/3.>.51)!=(group==2)))continue;
        dst[used++]=a;dst[used++]=b;dst[used++]=c;
        remap[a]=remap[b]=remap[c]=0;
    }
    int nv=0;
    for(int i=0;i<n;i++)if(remap[i]==0){keep[nv]=i;remap[i]=nv++;}
    for(int i=0;i<used;i++)dst[i]=remap[dst[i]];
    *count=nv;return used/3;
}
extern "C" void normals(int n,int nf,const float* p,const int* f,float* out) {
    std::vector<double> acc(3*n);
    for(int i=0;i<nf;i++,f+=3){
        float u[3],v[3];
        for(int j=0;j<3;j++){
            u[j]=p[3*f[1]+j]-p[3*f[0]+j];
            v[j]=p[3*f[2]+j]-p[3*f[0]+j];
        }
        for(int j=0;j<3;j++){
            int a=(j+1)%3,b=(j+2)%3;
            float w=u[a]*v[b]-u[b]*v[a];
            for(int k=0;k<3;k++)acc[3*f[k]+j]+=w;
        }
    }
    for(int i=0;i<n;i++){
        auto a=&acc[i*3];
        double d=std::max(1e-12,std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]));
        for(int j=0;j<3;j++)out[i*3+j]=a[j]/d;
    }
}
// AABB support against the five camera half spaces. This only discards
// meshes that cannot project onto any thermal ray, never changes the RTX scene.
extern "C" int outside(const float *bounds,const float* v) {
    const float* lo=bounds;const float* hi=bounds+3;
    for(int i=0;i<5;i++) {
        float val=i?0:-6;
        for(int k=0;k<3;k++){
            float a=v[9+k]*(i==0?1:i<3?145:82);
            if(i)a+=(i%2?1:-1)*v[12]*v[(i<3?3:6)+k];
            val+=a*((a>0?hi[k]:lo[k])-v[k]);
        }
        if(val<-.1f)return 1;
    }
    return 0;
}

// Two 41x41 finite-volume films. The directional passes use the pre-step
// head. Keep the subtract/add order of each array slice, including edges.
constexpr int side=41, cells=side*side;
constexpr double pitch=1.25, cell=pitch*pitch;
inline double thickness(double g,int j) { return g*1000/((j?.96:1.24)*cell); }
inline double degrees(double h,int j) {
    if (!j) return h/3.35;
    return h<=47.2 ? h/2.95 : h<127.25 ? 16+(h-47.2)/(2.95+24./19) : (h-24)/2.95;
}
extern "C" void flow(int j,double amount,double *both,double *energy,const double *base,
    const unsigned char *mask,const double *melt,const double *curd,const double *slip,
    const double *texture,const double *blade) {
    double *g=both+j*cells, *e=energy+j*cells;
    double h[cells],z[cells],slope[cells],mob[cells],dm[cells]={},de[cells]={};
    for(int i=0;i<cells;i++){
        h[i]=thickness(g[i],j);
        z[i]=base[i]+h[i];
        if(j)z[i]+=thickness(both[i],0);
        slope[i]=j?(2.95-1.33*melt[i])*(1+.23*curd[i]+.12*slip[i]):.59+.18*texture[i];
        mob[i]=j?(.005+.014*melt[i])*amount:.025*amount;
        if(blade){
            z[i]+=(j?.66*(1-.31*curd[i]-.23*slip[i]):.47)*blade[i];
            double b=std::min(1.,blade[i]/2.5);
            slope[i]*=1-(j?.60:.77)*b;
            mob[i]+=(j?.077:.11)*b;
        }
    }
    double massflow[cells],energyflow[cells];
    for(int dir=0;dir<4;++dir){
        int dx=dir==3?-1:dir==1?0:1, dy=dir==0?0:1, off=dy*side+dx;
        double d=dir>1?std::sqrt(2.):1.;
        for(int y=0;y<side-dy;y++)for(int x=dx<0;x<side-(dx>0);x++){
            int a=y*side+x,b=a+off;
            double diff=z[a]-z[b];
            int src=diff>0?a:b;
            double excess=std::max(0.,std::abs(diff)/d-.5*(slope[a]+slope[b]));
            double frac=mask[a]&&mask[b]?std::min(.10,mob[src]*excess/(d*std::max(.10,h[src]))):0;
            dm[a]-=massflow[a]=frac*(diff>0?g[a]:-g[b]);
            de[a]-=energyflow[a]=frac*(diff>0?e[a]:-e[b]);
        }
        for(int y=0;y<side-dy;y++)for(int x=dx<0;x<side-(dx>0);x++){
            int a=y*side+x;
            dm[a+off]+=massflow[a]; de[a+off]+=energyflow[a];
        }
    }
    for(int i=0;i<cells;i++){g[i]+=dm[i]; e[i]+=de[i];}
}
// Arrays for reductions stay in the caller so the food heat balance uses
// the same NumPy summation as the scalar implementation, jam before cream.
extern "C" void conduction(int j,double core,double skin,double radius,
    const double *radial,const double *both,double *energy,double *temps,
    double *melt,double *thermal,double *back,double *net) {
    const double *g=both+j*cells;
    double *e=energy+j*cells;
    double h[cells];
    for(int i=0;i<cells;++i)h[i]=thickness(g[i],j);
    for(int i=0;i<cells;++i){
        double T=degrees(e[i]/std::max(1.e-10,g[i]),j);
        double r=radial[i]/radius;
        bool jam=j&&both[i]>1.e-6;
        double under=jam?temps[i]:core+(skin-core)*(r*r*r);
        double k=std::min(cell*1.e-6*(j?318:405)/(1+.41*h[i]),.22*3*g[i]/.05);
        if(jam)k=std::min(k,9*both[i]);
        double heat=k*(under-T)*.05;
        int x=i%side,y=i/side;
        double dx=(h[i+(x<40)]-h[i-(x>0)])/(x>0&&x<40?2*pitch:pitch);
        double dy=(h[i+(y<40)*side]-h[i-(y>0)*side])/(y>0&&y<40?2*pitch:pitch);
        double area=std::sqrt(1+dx*dx+dy*dy);
        double air=std::min(cell*1.e-6*18*area,g[i]*4)*(21.-T)*.05;
        if(!j && both[cells+i]>=1.e-6)air=0.;
        back[i]=jam?heat:0.;
        if(j){
            energy[i]-=back[i];
            temps[i]=energy[i]/std::max(1.e-10,both[i]*3.35);
        }
        thermal[i]=heat-back[i];
        net[i]=heat+air;
        e[i]+=net[i];
        double v=degrees(e[i]/std::max(1.e-10,g[i]),j);
        temps[cells*j+i]=v;
        if(j)melt[i]=clamp((v-16)/19);
    }
}

// Evaluate the nonzero support of the original separable cubic stencil.
// The two concentrations use exactly the same mass cutoff as the probes.
constexpr int m=87, samples=m*m;
extern "C" void film(int j, const double *W, const double *g,const double *energy,
              const double *smooth,double *floor,double *temp,double *melt,unsigned char *wet) {
    struct Volume { double all, mass, heat; };
    Volume mid[m*side]={};
    for(int y=0;y<m;y++)for(int u=std::max(0,(y-6+1)/2);u<=std::min(40,y/2);u++){
        double k=W[y*side+u];
        for(int x=0;x<side;x++){
            int i=u*side+x;
            auto &v=mid[y*side+x];
            v.all+=k*g[i];
            if(g[i]>1.e-6){v.mass+=k*g[i]; v.heat+=k*energy[i];}
        }
    }
    double h[samples],inside[samples],relief[samples],sum=0.,weight=0.;
    for(int y=0;y<m;y++)for(int x=0;x<m;x++){
        int idx=y*m+x;
        Volume v={};
        for(int u=std::max(0,(x-6+1)/2);u<=std::min(40,x/2);u++){
            double k=W[x*side+u];
            auto &r=mid[y*side+u];
            v.all+=k*r.all;v.mass+=k*r.mass;v.heat+=k*r.heat;
        }
        temp[idx]=degrees(v.mass>0?v.heat/v.mass:0,j);
        melt[idx]=j?clamp((temp[idx]-16)/19):temp[idx];
        h[idx]=thickness(v.all,j);
        wet[idx]=h[idx]>.015&&v.mass>0;
        if(!j){
            inside[idx]=std::min(1.,h[idx]/1.7);
            weight+=inside[idx];
            sum+=inside[idx]*(smooth[idx]-floor[idx]);
        }
    }
    if(!j){
        double bias=sum/std::max(1.e-12,weight),a=INFINITY;
        for(int i=0;i<samples;i++){
            relief[i]=inside[i]*(smooth[i]-floor[i]-bias);
            if(relief[i]<0)a=std::min(a,h[i]/-relief[i]);
        }
        for(int i=0;i<samples;i++) h[i]+=std::min(1.,.88*a)*relief[i];
    }
    for(int i=0;i<samples;i++)floor[i]+=h[i];
}
extern "C" void coating(int j,int n,const int *idx,const double *coarse,const double *grain,
   const double *origin,const double *floor,const double *melt,const double *T,
   float *p,float *c,float *temp) {
    constexpr double a[]={.99,.897,.675},b[]={.99,.718,.32};
    constexpr double d[]={.046,.0008,.003},e[]={.277,.006,.021},seed[]={.385,.091,.026};
    for(int i=0;i<n;i++,p+=3,c+=3){
        int k=idx[i];
        p[0]=(k%m-43)*.625+origin[0];p[1]=(k/m-43)*.625+origin[1];p[2]=floor[k]+origin[2];
        temp[i]=T[k];
        double v=grain[k],t=clamp(j?.15+.13*coarse[k]+.55*melt[k]:.46+.31*coarse[k]+.085*v);
        for(int l=0;l<3;l++)c[l]=clamp(j?blend(a[l],b[l],t)*(.989+.029*v):
                                              v>1.78?seed[l]:blend(d[l],e[l],t),.001);
    }
}

// A shell is evaluated on every exposure. Bound the USD change filter by
// comparison with the last PUBLISHED values, never with the last solver step.
extern "C" void difference(int n,const float *p,const float *oldp,
                           const float *c,const float *oldc,float *error) {
    float pos=0.f,albedo=0.f;
    for(int i=0;i<n;++i){
        pos=std::max(pos,std::abs(p[i]-oldp[i]));
        albedo=std::max(albedo,std::abs(c[i]-oldc[i]));
    }
    error[0]=pos;error[1]=albedo;
}

// Rasterize consecutive parts into private planes. The host reduces these
// planes in original part order using the same strict less-than z test.
#include <cstdint>
extern "C" void project_parts(int count,const intptr_t *parts,const float *view,
                   const float *depth,float *z,float *out,int *ids) {
    for(int i=0;i<count;i++,parts+=7){
        const float *box=reinterpret_cast<const float*>(parts[6]);
        if (box && outside(box,view))continue;
        draw(parts[0],parts[1],parts[2],reinterpret_cast<const float*>(parts[3]),
             reinterpret_cast<const int*>(parts[4]),reinterpret_cast<const float*>(parts[5]),
             view,depth,z,out,ids);
    }
}

// One live face per call. Preserve both layer stencils, compact vertex
// order, wet boundaries and the split into clotted and melted material.
extern "C" void dressed(double radius,double rise,int upper,double height,
    const double *warp,const double *section,const double *W,const double *smooth,
    const double *g,const double *energy,const int *tri,const double *coarse,
    const double *fine,const double *origin,int *sizes,float *p,int *f,float *c,float *t) {
    double floor[samples],T[samples],melt[samples];
    unsigned char wet[samples];
    int keep[samples],nv;
    // Empty layers have no triangles, even if this buffer held a prior exposure.
    std::fill_n(sizes,6,0);
    cut_floor(radius,rise,upper,height,warp,section,floor);
    for(int j=0;j<2;j++){
        double total=0.;
        for(int i=0;i<cells;i++)total+=g[j*cells+i];
        if(total<.0001)continue;
        film(j,W,g+j*cells,energy+j*cells,smooth,floor,T,melt,wet);
        for(int group=j;group<=2*j;group++){
            int nf=compact(group,2*(m-1)*(m-1),samples,tri,wet,melt,keep,f,&nv);
            sizes[2*group]=nv;sizes[2*group+1]=nf;
            coating(j,nv,keep,coarse,fine,origin,floor,melt,T,p,c,t);
            p+=3*nv;f+=3*nf;c+=3*nv;t+=nv;
        }
    }
}

// Pack the original, disjoint material spans directly. No new triangles,
// coordinate conversions or filtering. Preserve ascending local index order.
#include <cstring>
extern "C" void pack_parts(int n,const intptr_t* parts,float* p,int* f,float* c,float* boxes){
    int offset=0;
    for(int k=0;k<n;k++,parts+=5){
        const int nv=parts[0], nf=parts[1];
        auto pos=reinterpret_cast<const float*>(parts[2]);
        auto idx=reinterpret_cast<const int*>(parts[3]);
        auto rgb=reinterpret_cast<const float*>(parts[4]);
        extrema(nv,pos,boxes+6*k);
        std::memcpy(p,pos,3*nv*sizeof(float));
        std::memcpy(c,rgb,3*nv*sizeof(float));
        for(int j=0;j<3*nf;j++) f[j]=idx[j]+offset;
        offset+=nv;
        p+=3*nv; c+=3*nv; f+=3*nf;
    }
}

// Sum in the same eight-lane pairwise order as a contiguous float64 field.
// In particular a load reduction is fed back into the very next 240 Hz step.
static double field_sum(const double *a,int n=cells){
    if(n>128){
        int k=(n/2)&~7;
        return field_sum(a,k)+field_sum(a+k,n-k);
    }
    double s[8]={};
    int i=0;
    for(;i+7<n;i+=8)for(int k=0;k<8;k++)s[k]+=a[i+k];
    double v=((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
    for(;i<n;i++)v+=a[i];
    return v;
}

static double scoop(double g,int j){
    return g*1000*(j?1.34:1.57)/(3.141592653589793*13*15*(j?.96:1.24));
}

// One compliant substep. The controller retains the multi-lot ledger and
// reaction, and calls again only after updating tool velocity and position.
extern "C" void press(int j,double dt,double ds,double dx,double dy,double body_z,
    double blade_z,double load,double H,double *both,double *energy,const double *base,
    const unsigned char *mask,const double *melt,const double *curd,const double *slip,
    const double *texture,const double *foot,double *result){
    double contact[cells],pen[cells],weight[cells];
    const double drop=scoop(load,j);
    bool touching=false;
    for(int i=0;i<cells;i++){
        double height=base[i]+thickness(both[i],0);
        if(j)height+=thickness(both[cells+i],1);
        pen[i]=std::max(0.,height+body_z-blade_z+drop*foot[i]);
        contact[i]=pen[i]*foot[i];
        touching|=contact[i]>.002;
    }
    std::fill_n(result,5,0.);
    if(!touching)return;
    const double force=result[0]=std::min(3.15,.0055*cell*field_sum(contact));
    double *g=both+j*cells,*e=energy+j*cells;
    if(load>1.e-9){
        for(int i=0;i<cells;i++)weight[i]=foot[i]*std::min(1.,pen[i]/2.);
        const double rate=force*((j?.34:.33)*ds+(j?4.9:7.3)*dt);
        double request=std::min(rate,field_sum(weight)*cell*(.0011*ds+.032*dt));
        // The loaded blade carries a single species, checked on pickup.
        double dm=result[1]=load*clamp(request/load);
        for(int i=0;i<cells;i++)
            weight[i]*=j?1+.40*curd[i]+.22*slip[i]+.09*texture[i]:1+.26*texture[i];
        const double total=field_sum(weight);
        for(int i=0;i<cells;i++){
            const double add=dm*weight[i]/total;
            g[i]+=add;
            e[i]+=add*H;
        }
    }
    // Transport along Y, then X. Each pass reads the whole previous field.
    // The shear diagnostic includes blocked attempts, the flux never does.
    if(ds>1.e-6)for(int ax=1;ax>=0;--ax){
        double move=ax?dy:dx;
        if(move==0.)continue;
        int stride=ax?side:1, off=move>0?stride:-stride;
        double draw[cells],mg[cells],en[cells];
        for(int i=0;i<cells;i++){
            const double scale=j?(.30+.15*melt[i])*(1+.62*slip[i]):.47;
            double frac=std::min(.42,std::abs(move)*scale/pitch*foot[i]*
                              std::min(1.,force*1.6)*std::min(1.,pen[i]/1.5));
            draw[i]=frac*g[i];
            int u=(i/stride)%side;
            if(u==(move>0?side-1:0)||!mask[i+off])frac=0.;
            mg[i]=g[i]*frac;
            en[i]=e[i]*frac;
        }
        result[3+ax]=std::copysign(pitch,move)*field_sum(draw);
        for(int i=0;i<cells;i++){
            bool edge=(i/stride)%side==(move>0?0:side-1);
            g[i]+=(edge?0.:mg[i-off])-mg[i];
            e[i]+=(edge?0.:en[i-off])-en[i];
        }
    }
    flow(j,.12,both,energy,base,mask,melt,curd,slip,texture,contact);
    double peak=-INFINITY,rest=scoop(load-result[1],j);
    for(int i=0;i<cells;i++)if(foot[i]>0.)
        peak=std::max(peak,base[i]+thickness(both[i],0)+thickness(both[cells+i],1)+rest*foot[i]);
    result[2]=std::max(0.,peak+body_z-blade_z);
}

// Record moments from the completed thermal state. Do not include sparse
// sub-threshold cells in the thermometer, but retain them in the ledger.
static void moments(int j,const double *g,const double *e,const double *t,
                    const double *melt,double *out){
    double active[cells],weighted[cells],x[cells],y[cells],melted[cells];
    int n=0;
    double minimum=INFINITY,maximum=-INFINITY,peak=0.;
    for(int i=0;i<cells;i++){
        if(g[i]>1.e-6){
            minimum=std::min(minimum,t[i]);
            maximum=std::max(maximum,t[i]);
            active[n]=g[i];
            weighted[n++]=g[i]*t[i];
        }
        x[i]=g[i]*((i%side-20)*pitch);
        y[i]=g[i]*((i/side-20)*pitch);
        peak=std::max(peak,g[i]);
        if(j)melted[i]=melt[i]*g[i];
    }
    out[5]=n*cell;
    if(!n)return;
    double total=out[0]=field_sum(g);
    out[1]=minimum;out[2]=field_sum(weighted,n)/field_sum(active,n);out[3]=maximum;
    out[4]=j?field_sum(melted):0.;
    out[6]=field_sum(x)/total;out[7]=field_sum(y)/total;
    out[8]=thickness(peak,j);out[9]=field_sum(e);
}

// The lower face precedes the crown. Within a face conduction into the
// cream updates jam enthalpy and temperature before either is reported.
extern "C" void exchange_face(int settle,double radius,double baked,double *body_t,
    double *g,double *energy,const double *base,const unsigned char *mask,double *melt,
    const double *curd,const double *slip,const double *texture,const double *radii,
    double *temps,double *flux,double *stats){
    double thermal[cells],back[cells],net[cells];
    bool present[2]={};
    for(int j=0;j<2;j++){
        const int start=j*cells;
        present[j]=std::any_of(g+start,g+start+cells,[](double v){return v!=0.;});
        if(!present[j])continue;
        conduction(j,body_t[1],body_t[2],radius,radii,g,energy,temps,melt,thermal,back,net);
        if(j)flux[0]-=field_sum(back);
        body_t[1]-=field_sum(thermal)/(baked*.53*2.65);
        flux[j]+=field_sum(net);
        if(settle){
            flow(j,.68,g,energy,base,mask,melt,curd,slip,texture,nullptr);
            for(int i=start;i<start+cells;i++){
                temps[i]=degrees(energy[i]/std::max(g[i],1.e-10),j);
                if(j)melt[i-start]=clamp((temps[i]-16)/19);
            }
        }
    }
    for(int j=0;j<2;j++){
        if(present[j])moments(j,g+j*cells,energy+j*cells,temps+j*cells,melt,stats+j*10);
        else stats[j*10+5]=0.;
    }
}

// One job owns both cut faces and all crust patches of one supported scone.
// All inputs are post-exchange, outputs are private to the current exposure.
// Each part keeps its original topology and its own last published reference.
extern "C" void service_piece(int count,const intptr_t *parts,const intptr_t *prior,
    const double *s,const double *noise,float *p,float *c,float *t,float *error,
    double height,const double *W,const int *tri,const intptr_t *layers,
    int *sizes,float *points,int *faces,float *colours,float *temperature){
    const double *tear[2]={};
    for(int k=0;k<count;k++,parts+=4,prior+=2,error+=2){
        int upper=parts[0],part=parts[1],n=parts[2];
        auto source=reinterpret_cast<const double*>(parts[3]);
        shell(part,n,source,s+16*upper,noise,p,c,t);
        if(part==3)tear[upper]=source;
        if(prior[0]){
            difference(3*n,p,reinterpret_cast<const float*>(prior[0]),
                       c,reinterpret_cast<const float*>(prior[1]),error);
        }else error[0]=error[1]=INFINITY;
        p+=3*n;c+=3*n;t+=n;
    }
    for(int upper=0;upper<2;upper++,layers+=6){
        // Column 4 of the matched tear template is fracture +/- pore depth.
        double section[97*97];
        for(int i=0;i<97*97;i++)section[i]=s[2]*.49+s[0]*tear[upper][13*i+4];
        auto a=[&](int k){return reinterpret_cast<const double*>(layers[k]);};
        dressed(s[1],s[0],upper,height,a(0),section,W,a(1),a(2),a(3),tri,a(4),a(5),
                s+16*upper+10,sizes,points,faces,colours,temperature);
        int nv=sizes[0]+sizes[2]+sizes[4], nf=sizes[1]+sizes[3]+sizes[5];
        sizes+=6;points+=3*nv;faces+=3*nf;colours+=3*nv;temperature+=nv;
    }
}

extern "C" int same_bytes(size_t n,const void *a,const void *b){
    return std::memcmp(a,b,n)==0;
}

// Cull using exactly project_parts' existing support test before dividing
// the workload. This table is private to the current thermal projection.
extern "C" int visible_parts(int n,intptr_t *table,const float *view){
    int used=0;
    for(int i=0;i<n;i++){
        intptr_t *row=table+7*i;
        auto box=reinterpret_cast<const float*>(row[6]);
        if(box && outside(box,view))continue;
        if(used!=i)std::copy_n(row,6,table+7*used);
        table[7*used+6]=0; // already tested
        used++;
    }
    return used;
}

// Use the first surface in part order for ties, as in the serial z-buffer.
extern "C" void merge_planes(int n,const intptr_t *planes){
    auto z=reinterpret_cast<float*>(planes[0]);
    auto t=reinterpret_cast<float*>(planes[1]);
    auto ids=reinterpret_cast<int*>(planes[2]);
    for(int i=1;i<n;i++){
        auto src=reinterpret_cast<const float*>(planes[3*i]);
        auto temp=reinterpret_cast<const float*>(planes[3*i+1]);
        auto label=reinterpret_cast<const int*>(planes[3*i+2]);
        for(int k=0;k<162*288;k++)if(src[k]<z[k]){
            z[k]=src[k];t[k]=temp[k];ids[k]=label[k];
        }
    }
}
