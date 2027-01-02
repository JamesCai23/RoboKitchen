// Local, unscaled metres. Keep all triangle indices including the slot edges.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>
using namespace std;
struct Vec {
    double x,y,z;
    double operator[](int k)const{return k==0?x:(k==1?y:z);}
    double &operator[](int k) {return k==0?x:(k==1?y:z);}
    Vec operator+(Vec p)const{return {x+p.x,y+p.y,z+p.z};}
    Vec operator-(Vec p)const{return {x-p.x,y-p.y,z-p.z};}
    Vec operator*(double t)const{return {x*t,y*t,z*t};}
};
struct Tri {int i,j,k;};
struct XYZ {float x,y,z;};
extern "C" void normals(int n,const Vec* v,int nf,const Tri* f,Vec* work,XYZ* result) {
    fill(work,work+n,Vec{0,0,0});
    for(int l=0;l<nf;l++){
        auto [i,j,k]=f[l];
        Vec b=v[j]-v[i],c=v[k]-v[i];
        Vec a={b.y*c.z-b.z*c.y,b.z*c.x-b.x*c.z,b.x*c.y-b.y*c.x};
        work[i]=work[i]+a;work[j]=work[j]+a;work[k]=work[k]+a;
    }
    for(int i=0;i<n;i++){
        auto [x,y,z]=work[i];
        double t=1./max(sqrt(x*x+y*y+z*z),1e-14);
        result[i]={float(x*t),float(y*t),float(z*t)};
    }
}
extern "C" void bounds(int n,const XYZ* v,XYZ* box) {
    float a=1.e10,b=a,c=a,d=-a,e=d,f=d;
    for(int i=0;i<n;i++){
        auto [x,y,z]=v[i];
        a=min(a,x);b=min(b,y);c=min(c,z);d=max(d,x);e=max(e,y);f=max(f,z);
    }
    box[0]={a,b,c};box[1]={d,e,f};
}
inline double dry(double z,double q,double h){
    double u=z/h;return z*(1.-.064*q*(1.-u*u));
}
extern "C" void move(int n,const Vec* src,Vec* dst,const double* p){
    auto [x,y,z,c,s,q,h]=*reinterpret_cast<const double(*)[7]>(p);
    for(int i=0;i<n;i++){
        auto a=src[i];double b=dry(a.z,q,h);
        dst[i]={a.x+x,(a.y*c-b*s)+y,(a.y*s+b*c)+z};
    }
}
static int trim(Vec *p,int count, int axis,double lim,double sign,Vec *out){
    int n=0;
    for(int k=0;k<count;k++){
        Vec a=p[k],b=p[(k+1)%count];
        bool i=(a[axis]-lim)*sign>=0,j=(b[axis]-lim)*sign>=0;
        if(i)out[n++]=a;
        if(i!=j)out[n++]=a+(b-a)*((lim-a[axis])/(b[axis]-a[axis]));
    }
    return n;
}
constexpr int block=64;
struct Box {Vec lo,hi;};
extern "C" void enclose(int nf,const Tri* f,const Vec* v,Box* bounds){
    for(int t=0;t<nf;t+=block){
        Vec a={1,1,1},b={-1,-1,-1};
        for(int j=t;j<min(t+block,nf);j++){
            for(int i:{f[j].i,f[j].j,f[j].k}){
                for(int k=0;k<3;k++){a[k]=min(a[k],v[i][k]);b[k]=max(b[k],v[i][k]);}
            }
        }
        bounds[t/block]={a,b};
    }
}
// Monotone z contraction followed by affine transform into the blade frame.
// Intervals include the entire triangle, even with all vertices outside steel.
extern "C" void closest(int nf,const Tri* f,const Vec* v,const Box* boxes,
        const double* p,const double* panels,Vec* out){
    auto [dx,dy,dz,c,s,cy,sy,cp,slope,q,h]=*reinterpret_cast<const double(*)[11]>(p);
    double best=numeric_limits<double>::infinity();
    auto transform=[=](Vec a) {
        const double z=dry(a.z,q,h),X=a.x+dx,Y=a.y*c-z*s+dy,along=cy*Y-sy*X;
        return Vec{cy*X+sy*Y,along,dz+a.y*s+z*c+slope*along};
    };
    for(int t=0;t<nf;t+=block){
        auto [a,b]=boxes[t/block];
        a.z=dry(a.z,q,h);b.z=dry(b.z,q,h);
        Vec mid=(a+b)*.5,r=(b-a)*.5;
        double x=mid.x+dx,y=mid.y*c-mid.z*s+dy,l=cy*y-sy*x;
        double ry=abs(c)*r.y+abs(s)*r.z,rl=abs(cy)*ry+abs(sy)*r.x;
        if(l>rl+1e-12 || l+rl<-0.110*cp-1e-12 ||
           abs(cy*x+sy*y)>.030+abs(cy)*r.x+abs(sy)*ry+1e-12 ||
           dz+mid.y*s+mid.z*c+slope*l-abs(s)*r.y-abs(c)*r.z-abs(slope)*rl>best+1e-12) continue;
        for(int j=t;j<min(t+block,nf);j++){
            Vec A=transform(v[f[j].i]), B=transform(v[f[j].j]), C=transform(v[f[j].k]);
            if(min({A.z,B.z,C.z})>=best)continue;
            auto lo=min({A.x,B.x,C.x}), hi=max({A.x,B.x,C.x});
            auto back=min({A.y,B.y,C.y}), front=max({A.y,B.y,C.y});
            if(lo>.030 || hi<-.030 || back>0 || front<-.110*cp)continue;
            for(int k=0;k<36;k+=4){
                double L=panels[k],R=panels[k+1],D=panels[k+2]*cp,U=panels[k+3]*cp;
                if(hi<L || lo>R || back>U || front<D)continue;
                Vec x[12]={A,B,C},y[12];
                int n=trim(x,3,1,U,-1,y);
                n=trim(y,n,1,D,1,x); n=trim(x,n,0,L,1,y); n=trim(y,n,0,R,-1,x);
                for(int w=0;w<n;w++)if(x[w].z<best){*out=x[w];best=x[w].z;}
            }
        }
    }
    out->z=best;
}
struct Tint {float r,g,b;};
struct Mix {Tint mult,bias,crumb;float vein,wet;};
extern "C" void shade(int n,const Mix* coeff,const int* idx,const Tint* dye, float moisture,Tint* result){
    for(int i=0;i<n;i++){
        const Mix& k=coeff[i];
        const Tint& d=dye[idx[i]];
        float a=k.vein*(.7f+.3f*moisture);
        float b=1.f-k.wet*moisture;
        auto mix=[&](float factor,float channel,float bias,float crumb){
            return clamp(((factor*channel+bias)*(1.f-a)+crumb*a)*b,0.f,1.f);
        };
        result[i]={mix(k.mult.r,d.r,k.bias.r,k.crumb.r),
                   mix(k.mult.g,d.g,k.bias.g,k.crumb.g),
                   mix(k.mult.b,d.b,k.bias.b,k.crumb.b)};
    }
}
extern "C" void probe(int n,const XYZ* points,const double* strips,const Vec* rows,double* nearest){
    // Bounds of the nine strips from the *current USD* in blade space.
    // Reject only provably outside vertices, or ones whose closest
    // possible vertical separation cannot reduce this sample's minimum.
    double lo=strips[0],hi=strips[1],back=strips[2],front=strips[3],high=strips[4];
    for(int k=5;k<45;k+=5){
        lo=min(lo,strips[k]);hi=max(hi,strips[k+1]);
        back=min(back,strips[k+2]);front=max(front,strips[k+3]);
        high=max(high,strips[k+4]);
    }
    double best=*nearest;
    for(int i=0;i<n;i++){
        auto [a,b,c]=points[i];
        Vec p=Vec{a,b,c}-rows[3];
        Vec proj=rows[0]*p.x+rows[1]*p.y+rows[2]*p.z;
        if(proj.z-high>=best || proj.x<lo || proj.x>hi || proj.y<back || proj.y>front)continue;
        for(int k=0;k<45;k+=5){
            if(proj.x>=strips[k] && proj.x<=strips[k+1] &&
               proj.y>=strips[k+2] && proj.y<=strips[k+3]){
                best=min(best,proj.z-strips[k+4]);
            }
        }
    }
    *nearest=best;
}

// Area vectors are affine in drying fraction q: only local Z contracts,
// and a triangle cross product contains no z*z term. Interpolate the two
// *unnormalized* fields, rotate, then normalize once at the current pose.
extern "C" void project_cell(int n, const Vec *v, const Vec *from, const Vec *to,
                             const double *pose, XYZ *out, XYZ *normal) {
    auto [x,y,z,c,s,q,h]=*reinterpret_cast<const double(*)[7]>(pose);
    for(int i=0;i<n;++i){
        const Vec a=v[i];
        double b=dry(a.z,q,h);
        out[i]={float(a.x+x),float((a.y*c-b*s)+y),float((a.y*s+b*c)+z)};
        Vec u=from[i]+(to[i]-from[i])*q;
        double w=1./max(sqrt(u.x*u.x+u.y*u.y+u.z*u.z),1e-14);
        normal[i]={float(u.x*w),float((u.y*c-u.z*s)*w),float((u.y*s+u.z*c)*w)};
    }
}
extern "C" void toast_surface(int n,const float* scale,const float* rough,
                              float dose,const float* base,Tint* out){
    for(int i=0;i<n;i++){
        float s=min(1.f,dose*scale[i]);
        out[i]={(base[0]+base[3]*s)*rough[i],(base[1]+base[4]*s)*rough[i],
                (base[2]+base[5]*s)*rough[i]};
    }
}

// Match the contiguous double reduction used for both moment sums.
// Retain all hit indices in food order, including arbitrarily dense contacts.
static double sum_moments(const double *x, int n) {
    if(n<8){
        double sum=0.;
        for(int i=0;i<n;i++)sum+=x[i];
        return sum;
    }
    if(n>128){
        int mid=(n/2)&~7;
        return sum_moments(x,mid)+sum_moments(x+mid,n-mid);
    }
    double a[8];
    copy_n(x,8,a);
    int i=8;
    for(;i+8<=n;i+=8)for(int j=0;j<8;j++)a[j]+=x[i+j];
    double sum=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
    for(;i<n;i++)sum+=x[i];
    return sum;
}

// Live rotor input per 1/240 s substep. Compute the swept hits before
// transport, then reduce torques in original parcel order before returning.
extern "C" double circulate(int n,Vec* P,Vec* V,const double* grams,const unsigned char* core,
                         const double* phi,const double* fraction,const Vec* center,
                         double angle,double w,double sweep,double h,int* hits,double* moments,double *work) {
    constexpr double pi=3.141592653589793;
    int k=0;
    for(int i=0;i<n;i++){
        if(!core[i])continue;
        Vec d=P[i]-*center;
        double radius=sqrt(d.x*d.x+d.y*d.y);
        if(!(radius<.102 && d.z<.105 && d.z>0.))continue;
        double theta=atan2(d.y,d.x);
        double phase=phi[i]+sweep*.071,a=theta+.067*w*h;
        double r=.053+.029*sin(phase*1.17);
        Vec q=*center+Vec{cos(a)*r,sin(a)*r,.023+.016*cos(phase)};
        double mass=grams[i]*.001;
        Vec f=(q-P[i])*(66.*66.)-V[i]*(1.9*66.)+Vec{0.,0.,9.81};
        double length=sqrt(f.x*f.x+f.y*f.y+f.z*f.z);
        f=(f*min(1.,45./max(1.e-10,length)))*mass;
        V[i].x+=h*(f.x/mass);V[i].y+=h*(f.y/mass);V[i].z+=h*(f.z/mass-9.81);
        P[i]=P[i]+V[i]*h;
        // Only the pre-transport slab swept by the two blade edges needs
        // an azimuth test. Keep all parcels in the force/transport solve.
        if(!(abs(d.z-.014)<.008 && radius<.092 && radius>.016))continue;
        double edge=fmod(angle-theta+pi/2,pi);
        if(edge<0.)edge+=pi;
        if(abs(edge-pi/2)<w*h*.5+.05){
            hits[k]=i;
            moments[k++]=radius*(grams[i]*(.046+.56*(1.-fraction[i])));
        }
    }
    const double gain=min(1.,.24/max(1e-9,sum_moments(moments,k)));
    for(int j=0;j<k;j++){
        moments[j]*=gain;
        work[hits[j]]+=moments[j]*w*h;
    }
    return sum_moments(moments,k);
}

// No change in the area field under pure translation of a thermal cell.
extern "C" void translate_cell(int n,const Vec *v,const double *pose,XYZ *out) {
    auto [x,y,z,c,s,q,h]=*reinterpret_cast<const double(*)[7]>(pose);
    for(int i=0;i<n;++i){
        Vec a=v[i]; double b=dry(a.z,q,h);
        out[i]={float(a.x+x),float((a.y*c-b*s)+y),float((a.y*s+b*c)+z)};
    }
}

// All four portions at one physical substep. Each pair of crust faces
// samples the same old centre and oil. Keep the 8-element sum tree.
static inline double sum8(const double *a){
    return ((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
}
extern "C" void exchange(double t,double h,double *s,void *const *buf) {
    auto d=[&](int k){return static_cast<double*>(buf[k]);};
    auto *T=d(0), *mass=d(1), *contact=d(2), *migration=d(3), *wet=d(4);
    auto *evap=d(5), *steam=d(6), *flux=d(7), *dwell=d(8), *brown=d(9), *fat=d(10);
    auto *bread=d(11), *loss=d(12), *toast=d(13), *turn=d(14), *clampN=d(15);
    auto *side=d(16), *grams=d(17), *breadCap=d(18);
    auto *served=static_cast<const unsigned char*>(buf[19]);
    auto *fill=static_cast<const unsigned char*>(buf[20]);
    auto *lid=static_cast<const int64_t*>(buf[21]);
    double &pan=s[0], &oil=s[1], &film=s[2], &stone=s[3], &power=s[4];
    power=t>=42 && t<476 ? clamp((184.-pan)*104.,0.,1520.) : 0.;
    double q=film>0 ? (pan-oil)*45. : 0.;
    pan+=h*(power-q-1.47*(pan-22.))/390.;
    double uptake[8], cover=min(1.,film/4.);
    for(int g=0;g<4;g++){
        double core=T[3*g+1], into[2];
        double reserve=max(0.,.10*mass[g]-(migration[g*2]+migration[g*2+1]));
        for(int j=0;j<2;j++){
            const int i=2*g+j;
            double &a=T[3*g+2*j], touch=contact[i];
            double bridge=(a-core)*.98;
            flux[i]=touch*(oil-a)*3.05*cover;
            double drive=clamp((a-94.)/37.,0.,1.)*clamp((core-35.)/47.,0.,1.);
            double feed=drive*.018*(.36+.64*touch)*reserve/(reserve+3.);
            double moved=min(feed*h,reserve*.5);
            migration[i]+=moved;
            wet[i]+=moved;
            double advect=(core-a)*4.18*moved/h;
            double rate=max(a-96.,0.)*.0029*wet[i]/(.18+wet[i]);
            double vap=min(rate*h,wet[i]);
            wet[i]-=vap;
            evap[i]+=vap;
            steam[i]=vap/h*touch*cover;
            a+=(h*(flux[i]+advect-bridge-.123*(a-22.)*(1.-touch))-vap*2256.)/34.;
            into[j]=bridge-advect;
            dwell[i]+=touch*h;
            brown[i]+=h*(1.-brown[i])*max(0.,a-115.)*.00062/(1.+wet[i]);
            uptake[i]=h*.014*touch*max(0.,1.-fat[i]/3.2)*min(1.,film);
            fat[i]+=uptake[i];
        }
        T[3*g+1]+=h*(into[0]+into[1])/max(250.,mass[g]*3.44-68.);
    }
    s[5]=sum8(steam);
    oil+=h*(q-sum8(flux)-.23*(oil-22.))/max(15.,film*2.);
    film-=sum8(uptake);
    double heat=t>=395 && t<457 ? clamp((194.-stone)*130.,0.,1280.) : 0.;
    stone+=h*(heat-1.2*(stone-22.))/160.;
    for(int g=0;g<4;g++){
        double &b=bread[g], r=(stone-b)*(stone>b ? 2.8 : .3);
        double dry=max(0.,b-92.)*.00096;
        loss[g]+=dry*h;
        b+=h*(r-.30*(b-22.)-2256.*dry)/breadCap[g];
        toast[g]+=h*max(0.,b-121.)*.0014*(1.-toast[g]);
    }
    if(none_of(served,served+24,[](unsigned char a){return a!=0;}))return;
    for(int g=0;g<4;g++){
        auto transfer=[&](double& a,double ca,int k,double conductance){
            double &b=side[k*4+g];
            double joules=h*conductance*(a-b);
            a-=joules/ca;
            b+=joules/(3.65*grams[k*4+g]);
        };
        transfer(bread[g],breadCap[g],0,.36*served[g]);
        for(int j=0;j<2;j++){
            bool down=(cos(turn[g])<0.)==j;
            transfer(T[3*g+2*j],34.,0,.54*(fill[g]&&down));
            transfer(T[3*g+2*j],34.,1,.46*(fill[g]&&!down&&served[4+g]));
        }
        for(int k:{1,2,4})transfer(bread[g],breadCap[g],k,.32*(lid[g]==k&&clampN[g]>0));
        transfer(bread[g],breadCap[g],3,.09*served[12+g]);
        transfer(side[4+g],3.65*grams[4+g],2,.1*served[8+g]);
        transfer(side[8+g],3.65*grams[8+g],4,.1*served[16+g]);
    }
}

// Exact float comparison (including the previous equality of +/-0).
// Avoid a second full-sized boolean array for every point / normal / dye.
extern "C" int same_floats(int n,const float *a,const float *b) {
    for(int i=0;i<n;i++)if(a[i]!=b[i])return 0;
    return 1;
}

// Coefficients fixed by one released portion. Sample grain BEFORE the
// weak edge opens, then move the same local contact vertices along Y.
// Base colours include the exact per-lot RNG variation from the solver.
extern "C" void local_fields(int n,Vec *points,const Vec *base,const Vec *colours,
                    int g,double fracture,const int *ids,const Tint *bank,Mix *out){
    const double origin=.008*sin(2.9*g+.7);
    for(int i=0;i<n;i++){
        const auto [x,y,z]=points[i];
        double a=sin(1430*x+389*y+g+.82*sin(428*y+311*z));
        double b=cos(1251*y-830*z+g*2+.76*sin(691*x+g));
        double c=sin(890*x+1413*z-97*y);
        double porosity=pow(clamp((a+b+.5*c-1.15)/1.12,0.,1.),1.4);
        double pore=1.-.76*porosity;
        double leaf=sin(637*x+g+1.2*cos(513*y+451*z))*cos(431*y+721*z);
        double blend=clamp((leaf-.68)*2.2,0.,.59);
        double axis=origin+.0022*sin(530*z+g)+.0015*sin(831*y);
        double front=clamp((-y-.024)/.021,0.,1.);
        double d=(x-axis)/.010;
        double weak=front>0. ? exp(-(d*d))*front : 0.;
        double fine=sin(1460*y+718*z+g)*cos(1400*x+318*z);
        points[i].y+=(.009+.0019*fine)*weak*fracture;
        double seed=clamp(.55+fine*.65,0.,1.);
        double core=clamp(1.-abs(z)/.009,0.,1.);
        auto dye=bank[ids[i]];
        auto factor=[&](int j,float channel){
            return float(base[i][j]*(1.-blend)*pore/channel);
        };
        auto herb=[&](int j){return float(blend*colours[0][j]*pore);};
        auto crumb=[&](int j){return float(colours[1][j]*(1.-seed)+colours[2][j]*seed);};
        out[i]={{factor(0,dye.r),factor(1,dye.g),factor(2,dye.b)},
                {herb(0),herb(1),herb(2)},{crumb(0),crumb(1),crumb(2)},
                float(core*(.32+.67*weak)),float(.17*front*(.25+.75*weak))};
    }
}

// Accumulate both area-vector bases in one traversal. The face order
// for each vertex is identical to normals(), with no interim normalization.
extern "C" void cell_areas(int n,const Vec *v,int count,const Tri *faces,
                           double h,double *z,Vec *a,Vec *b){
    fill(a,a+n,Vec{});
    fill(b,b+n,Vec{});
    for(int i=0;i<n;i++)z[i]=dry(v[i].z,1.,h);
    for(int k=0;k<count;k++){
        auto [i,j,l]=faces[k];
        Vec u=v[j]-v[i],w=v[l]-v[i];
        Vec p={u.y*w.z-u.z*w.y,u.z*w.x-u.x*w.z,u.x*w.y-u.y*w.x};
        u.z=z[j]-z[i];w.z=z[l]-z[i];
        Vec q={u.y*w.z-u.z*w.y,u.z*w.x-u.x*w.z,p.z};
        a[i]=a[i]+p; a[j]=a[j]+p; a[l]=a[l]+p;
        b[i]=b[i]+q; b[j]=b[j]+q; b[l]=b[l]+q;
    }
}

// Bounded palm force for one portion. Resolve every parcel at each 1/240 s
// step, preserving index order for the force, position and velocity sums.
extern "C" void palm_step(int n,const int64_t *ids,const double *kg,Vec *P,Vec *V,
             const Vec *knots,const Vec *packed,int span,double blend,double comp,
             double dt,double floor,double *heights,double *vz,Vec *result){
    Vec sumP{},sumV{},sumF{};
    for(int i=0;i<n;i++){
        Vec &p=P[ids[i]],&v=V[ids[i]];
        const Vec first=knots[span*n+i];
        Vec path=span==3 ? first : first+(knots[(span+1)*n+i]-first)*blend;
        Vec target=path+(packed[i]-path)*comp;
        Vec a=(target-p)*(46.*46.)-v*(1.9*46.)+Vec{0.,0.,9.81};
        double length=sqrt(a.x*a.x+a.y*a.y+a.z*a.z);
        Vec force=(a*min(1.,85./max(1.e-10,length)))*kg[i];
        v.x+=dt*(force.x/kg[i]);
        v.y+=dt*(force.y/kg[i]);
        v.z+=dt*(force.z/kg[i]-9.81);
        p=p+v*dt;
        // Palm work uses closing velocity before the bearing impulse.
        heights[i]=p.z; vz[i]=v.z;
        if(p.z<floor){p.z=floor;v.z=max(0.,v.z);}
        sumP=sumP+p;sumV=sumV+v;sumF=sumF+force;
    }
    for(int j=0;j<3;j++){
        result[0][j]=sumP[j]/n;
        result[2][j]=sumV[j]/n;
    }
    result[1]=sumF;
}

// Triangular contributions in mesh order. NumPy still performs exactly
// the reference pairwise reduction for the conserved spread volume.
extern "C" void volume_terms(int n,const Tri *faces,const Vec *v,Vec *terms){
    for(int i=0;i<n;i++){
        auto [r,s,t]=faces[i];
        Vec a=v[r],b=v[s],c=v[t];
        terms[i]={a.x*(b.y*c.z-b.z*c.y),a.y*(b.z*c.x-b.x*c.z),a.z*(b.x*c.y-b.y*c.x)};
    }
}
extern "C" void tomato(int n,const Vec *src,Vec *dst,const double *p){
    auto [spread,packed,dx,dy,ox,oy,cx,cy,low,high]=*reinterpret_cast<const double(*)[10]>(p);
    for(int i=0;i<n;i++){
        auto [x,y,z]=src[i];
        x*=spread; y*=spread;
        if(packed){
            double u=max(.0001,(x+ox-cx)*dx),v=max(.0001,(y+oy-cy)*dy);
            double scale=min(1.,.053/max(sqrt(u*u+v*v),.0001));
            x+=packed*(u*scale*dx+cx-ox-x);
            y+=packed*(v*scale*dy+cy-oy-y);
            z=-.008+(z+.008)*(1.+.82*packed);
        }
        dst[i]={x,y,clamp(z,low,high)};
    }
}

// Translate original indexed parcels directly into the publishable float
// layout. The additions and area sums stay double, in original face order.
// Each disconnected grain reuses the same bounded local workspace.
extern "C" void gather3(int n,int stride,const int *ids,const XYZ *src,XYZ *dst){
    for(int i=0;i<n;i++)copy_n(src+stride*ids[i],stride,dst+stride*i);
}
extern "C" void parcels(int n,int stride,const int *ids,const Vec *offset,
        const Vec *center,XYZ *points,int nf,const Tri *faces,XYZ *normal){
    Vec local[160],sum[160];
    for(int i=0;i<n;i++){
        int src=ids?ids[i]:i;
        const Vec *base=offset+src*stride;
        XYZ *dst=points+i*stride;
        Vec p=center[i];
        for(int j=0;j<stride;j++){
            Vec a=base[j]+p;
            if(nf)local[j]=a;
            dst[j]={float(a.x),float(a.y),float(a.z)};
        }
        if(nf)normals(stride,local,nf,faces,sum,normal+i*stride);
    }
}

// Reduce only the 5 projections already made with the original BLAS call.
extern "C" void support5(int n,const double *x,double *out){
    for(int k=0;k<5;k++)out[k]=out[k+5]=x[k];
    for(int j=1;j<n;j++,x+=5)
        for(int k=0;k<5;k++){
            out[k]=min(out[k],x[k+5]);
            out[k+5]=max(out[k+5],x[k+5]);
        }
}

extern "C" int received(int n,const unsigned char*const* masks,const int *sizes){
    for(int i=0;i<n;i++)
        for(int j=0;j<sizes[i];j++)if(masks[i][j])return 0;
    return 1;
}

// A shell keeps its own triangle block across a break. Only live parents
// contribute surface area. Park all unused indices at the first live point
// (inside the exact composed bounds). No solver state is ever written here.
// The centres can be per grain (flour) or per shell (the loose bed).
extern "C" void surface_slots(int parents,int grains,int width,const unsigned char *live,
        const Vec *centres,const Vec *__restrict delta,const Vec *low,const Vec *high,XYZ *__restrict dst,XYZ *box){
    int first=0;
    while(first<parents && !live[first])++first;
    if(first==parents)return; // always checked by caller
    int anchor=first*grains;
    Vec p=centres[anchor]+delta[anchor*width];
    XYZ base={float(p.x),float(p.y),float(p.z)};
    Vec a=p,b=p;
    for(int i=0;i<parents;++i){
        if(!live[i]){
            fill_n(dst,grains*width,base);
            dst+=grains*width;
            continue;
        }
        for(int g=i*grains;g<(i+1)*grains;++g){
            Vec at=centres[g];
            // Translation and conversion to float are monotone. Use the
            // exact local extrema, once per grain instead of per vertex.
            Vec l=at+low[g],u=at+high[g];
            a={min(a.x,l.x),min(a.y,l.y),min(a.z,l.z)};
            b={max(b.x,u.x),max(b.y,u.y),max(b.z,u.z)};
            const Vec *src=delta+g*width;
            for(int j=0;j<width;++j){
                Vec q=at+src[j];
                dst[j]={float(q.x),float(q.y),float(q.z)};
            }
            dst+=width;
        }
    }
    box[0]={float(a.x),float(a.y),float(a.z)};
    box[1]={float(b.x),float(b.y),float(b.z)};
}

// Fixed indices. A dormant surface has zero area at an active centre.
// Like the original collapsed triangles, it never enlarges the extent.
extern "C" void grain_motion(int n,const int64_t *ids,const uint8_t *live,const Vec *pos,
        const XYZ *low,const XYZ *high,XYZ *out,XYZ *box){
    int first=0;
    while(first<n && !live[first])++first;
    if(first==n)return;
    XYZ a{1e10f,1e10f,1e10f}, b{-1e10f,-1e10f,-1e10f};
    for(int i=0;i<n;++i){
        Vec p=pos[ids[live[i]?i:first]];
        XYZ t{float(p.x),float(p.y),float(p.z)};
        out[i]=t;
        if(!live[i])continue;
        auto l=low[i],h=high[i];
        a={min(a.x,t.x+l.x),min(a.y,t.y+l.y),min(a.z,t.z+l.z)};
        b={max(b.x,t.x+h.x),max(b.y,t.y+h.y),max(b.z,t.z+h.z)};
    }
    box[0]=a;box[1]=b;
}

// Native cK ray registration. Count finite foreground rays directly from
// immutable pinned planes. Sparse or very large IDs use the NumPy fallback.
extern "C" int count_rays(int n,const uint32_t *id,const float *depth,
                          int capacity,int32_t *counts) {
    for(int i=0;i<n;++i){
        if(!(depth[i]>0.f && isfinite(depth[i])))continue;
        if(id[i]>=uint32_t(capacity))return 0;
        ++counts[id[i]];
    }
    return 1;
}
extern "C" void read_ck(int n,const uint32_t *id,const float *depth,
                        const uint16_t *lut,uint16_t *out) {
    for(int i=0;i<n;++i)
        out[i]=(depth[i]>0.f && isfinite(depth[i]))?lut[id[i]]:0;
}

// Auxiliary sensor registration for PointInstancer hits with no prim token.
// Test the actual deprojected optical sample against the *same* local faces
// bound at reset. No closest-centre lookup, hole filling or temporal labels.
struct Plane {float x,y,z,d;};
static bool on_skin(Vec p, const XYZ *v, int nf,const Tri *faces,const Plane *plane){
    auto dot=[](Vec u,Vec w){return u.x*w.x+u.y*w.y+u.z*w.z;};
    auto cross=[](Vec u,Vec w){return Vec{u.y*w.z-u.z*w.y,u.z*w.x-u.x*w.z,u.x*w.y-u.y*w.x};};
    auto point=[v](int j){auto a=v[j];return Vec{a.x,a.y,a.z};};
    // Submicrometre absolute error in the float32 optical and model frames.
    constexpr double eps2=4.e-7*4.e-7;
    for(int k=0;k<nf;++k){
        auto s=plane[k];
        // Conservative rejection, including float coefficient roundoff.
        if(abs(p.x*s.x+p.y*s.y+p.z*s.z+s.d)>4.1e-7)continue;
        auto [i,j,l]=faces[k];
        Vec a=point(i),u=point(j)-a,w=point(l)-a,q=p-a,normal=cross(u,w);
        double n2=dot(normal,normal),d=dot(q,normal);
        if(d*d>eps2*n2 || n2==0)continue;
        Vec h=cross(q,normal);
        double b=-dot(h,w),c=dot(h,u);
        auto inside=[&](double side,Vec edge){
            return side>=0 || side*side<=eps2*n2*dot(edge,edge);
        };
        if(inside(b,w)&&inside(c,u)&&inside(n2-b-c,w-u))return true;
    }
    return false;
}
extern "C" void identify_skin(int n,int width,int nf,const Tri *faces,const XYZ *v,const Plane *plane,
        const XYZ *low,const XYZ *high,const uint8_t *live,const XYZ *centres,const XYZ *box,
        const Vec *ray,const uint32_t *ids,const float *z,int samples,int capacity,int *matches){
    auto inside=[](Vec p,XYZ a,XYZ b){
        constexpr double eps=4.e-7;
        return p.x>=a.x-eps && p.x<=b.x+eps && p.y>=a.y-eps && p.y<=b.y+eps &&
               p.z>=a.z-eps && p.z<=b.z+eps;
    };
    // Neighbouring surfaces can both include a grazing first hit within
    // float precision. Keep the intersection of all compatible parents.
    vector<pair<uint32_t,int>> alternatives;
    for(int r=0;r<samples;++r){
        if(!(z[r]>0 && isfinite(z[r])) || ids[r]>=uint32_t(capacity))continue;
        int &hit=matches[ids[r]];
        if(hit< -1)continue;
        Vec p=ray[0]+(ray[1]+ray[2]*(r%288)+ray[3]*(r/288))*double(z[r]);
        if(!inside(p,box[0],box[1])){hit=-2;continue;}
        // One immutable prototype per native ID. Check EVERY finite sample.
        // A single contradiction leaves the unidentified ID unregistered.
        auto agrees=[&](int k){
            XYZ t=centres[k];
            Vec q=p-Vec{t.x,t.y,t.z};
            return inside(q,low[k],high[k]) && on_skin(q,v+k*width,nf,faces,plane+k*nf);
        };
        if(hit==-1){
            hit=-2;
            for(int k=0;k<n;++k)if(live[k] && agrees(k)){
                if(hit<0)hit=k;
                else alternatives.emplace_back(ids[r],k);
            }
        } else {
            if(!agrees(hit))hit=-2;
            for(auto &[id,k]:alternatives)if(id==ids[r] && k>=0){
                if(!agrees(k))k=-1;
                else if(hit<0){hit=k;k=-1;}
            }
        }
    }
    // Never assign a specific prototype when observations are ambiguous.
    for(auto [id,k]:alternatives)if(k>=0)matches[id]=-2;
}
