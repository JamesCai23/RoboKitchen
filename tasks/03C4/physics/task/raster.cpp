// Orthographic diagnostic rasterizer. Rasterize identical triangles at the same
// exposure into a shared colour, temperature, depth and region buffer.
#include <algorithm>
#include <cmath>
extern "C" void project(int width,int height,int nf,const int *face,
 const float *v,float *out) {
    constexpr int stride=10;
    for (int i=0;i<nf;i++) {
        const auto a=v+face[i*3]*stride,b=v+face[i*3+1]*stride,c=v+face[i*3+2]*stride;
        float xx=b[0]-a[0],xy=b[1]-a[1],yx=c[0]-a[0],yy=c[1]-a[1];
        float det=xx*yy-xy*yx;
        if (std::abs(det)<1e-8f) continue;
        int x0=std::max(0,int(std::floor(std::min({a[0],b[0],c[0]}))));
        int x1=std::min(width-1,int(std::ceil(std::max({a[0],b[0],c[0]}))));
        int y0=std::max(0,int(std::floor(std::min({a[1],b[1],c[1]}))));
        int y1=std::min(height-1,int(std::ceil(std::max({a[1],b[1],c[1]}))));
        for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
            float dx=x+.5f-a[0],dy=y+.5f-a[1];
            float u=(dx*yy-dy*yx)/det,t=(dy*xx-dx*xy)/det,s=1-u-t;
            if (u<0||t<0||s<0)continue;
            float z=s*a[2]+u*b[2]+t*c[2];
            auto p=out+8*(x+y*width);
            if(z>=p[0])continue;
            p[0]=z;
            for(int j=1;j<=4;j++)p[j]=s*a[j+2]+u*b[j+2]+t*c[j+2];
            auto near=(u>t&&u>s)?b:((t>s)?c:a);
            p[5]=near[7];p[6]=near[8];p[7]=near[9];
        }
    }
}
#include <vector>
#include <cstdint>
struct V3{
    float x,y,z;
    V3 operator-(V3 b)const{return {x-b.x,y-b.y,z-b.z};}
    V3 operator+(V3 b)const{return {x+b.x,y+b.y,z+b.z};}
    V3 operator*(float f)const{return {x*f,y*f,z*f};}
    float dot(V3 b)const{return x*b.x+y*b.y+z*b.z;}
    V3 normal()const{return *this*(1.f/std::sqrt(std::max(1.e-25f,dot(*this))));}
    V3 cross(V3 b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
extern "C" void world(int width,int height,int n,int nf,int id,const int *faces,
 const V3 *p,const V3 *albedo,const float *rough,const float *C,const int *tissue,
 const int *flake,const V3 *basis,float *out){
    std::vector<V3> N(n,{0,0,0});
    std::vector<float> tmp(n*10);
    for(int j=0;j<3*nf;j+=3){
        int a=faces[j],b=faces[j+1],c=faces[j+2];
        V3 v=(p[b]-p[a]).cross(p[c]-p[a]).normal();
        N[a]=N[a]+v; N[b]=N[b]+v; N[c]=N[c]+v;
    }
    for(int j=0;j<n;j++){
        float *v=&tmp[10*j];
        for(int k=0;k<3;k++)v[k]=p[j].dot(basis[k])+(&basis[3].x)[k];
        V3 ns=N[j].normal();
        float diff=.273f+.745f*std::max(0.f,ns.dot(basis[4]));
        float shine=.037f/std::max(.1f,rough[j])*std::pow(std::clamp(ns.dot(basis[5]),0.f,1.f),5.f/std::max(.01f,rough[j]*rough[j]));
        for(int k=0;k<3;k++)v[k+3]=(&albedo[j].x)[k]*diff+shine;
        v[6]=C[j];v[7]=float(id);
        v[8]=tissue?float(tissue[j]):-1;v[9]=flake?float(flake[j]):-1;
    }
    project(width,height,nf,faces,tmp.data(),out);
}
extern "C" void tone(int n,const float *buffer,unsigned char *rgb){
    static unsigned char gamma[8193];
    if (!gamma[8192])for(int i=0;i<=8192;i++)gamma[i]=std::round(255*std::pow(i/8192.f,1.f/2.2f));
    for(int j=0;j<n;j++)for(int k=0;k<3;k++)rgb[3*j+k]=gamma[std::clamp(int(8192*buffer[j*8+1+k]),0,8192)];
}

// Per-vertex evaluation of the same cell fields as Fillet.surface(). All fields
// are sampled in the current exposure. No previous image or ambient fill.
extern "C" void tissue_samples(int count,int nfaces,const int *indices,
    const double *weights,const int *faces,const unsigned char *interior,
    const double *ref,const double *cell,const double *opening,
    V3 *points,V3 *color,float *rough,float *T,int *visible,int *length,double *shift, const int *ids, int active,
    const double *optics,const double *profile){
    const double cooked[]={.932,.435,.269}, hazeColor[]={.987,.882,.760};
    const double burn[]={.54,.78,.905}, moist[]={.998,.747,.515};
    for (int index=0;index<count;index++){
        const int k=ids?ids[index]:index;
        const auto map=indices+k*16;
        const auto w=weights+k*10;
        const double *p=ref+11*k;
        double data[5]={0,0,0,0,0};
        double d=0.;
        double t=w[8];
        if(!active){
            // With zero opening the eight trilinear coefficients are exact.
            // Use the same addition order as the general equation below.
            for(int j=0;j<8;j+=2){
                const auto lo=cell+map[j]*5, hi=cell+map[j+1]*5;
                for(int l=0;l<5;l++)data[l]+=lo[l]*w[j]+hi[l]*w[j+1];
            }
        } else for(int j=0;j<4;j++){
            int left=map[8+j], own=map[12+j];
            int lo=map[2*j],hi=map[2*j+1];
            double a=opening[left], b=opening[left+9];
            double u=w[2*j],v=w[2*j+1];
            double ca=lo!=own?u*a/(a+.00025):0;
            double cb=hi!=own?v*b/(b+.00025):0;
            for(int l=0;l<5;l++){
                data[l]+=cell[lo*5+l]*(u-ca)+cell[hi*5+l]*(v-cb)+cell[own*5+l]*(ca+cb);
            }
            d+=.5*(u+v)*(a*(1-t)*(1-t)-b*t*t);
        }
        double phase=data[0],dry=data[1],brown=data[2],shrink=phase;
        shift[k]=d;
        double opened=std::min(1.,std::abs(d)/.00076);
        double thickness=data[4],w16=w[9],wet=(1-std::exp(-thickness/.000091))*w16;
        points[k]={float(p[0]*(1-.031*shrink)),float(p[1]*(1-.022*shrink)+d),
                   float(p[2]*(1-.032*shrink)+std::abs(d)*(.64+1.87*p[0]+4.3*p[2])+thickness*w16+phase*p[10])};
        const double site=p[7], lipid=p[8], ridge=p[9];
        const double scatter=phase*(.718+.109*dry+.046*lipid);
        const double diffuse=1.+.068*ridge-.065*dry;
        double haze=std::clamp(phase*(.042+.272*dry+(.53+.26*dry)*site),0.,.78);
        float c[3];
        for (int j=0;j<3;j++){
            double base=p[j+3];
            double q=base+scatter*(diffuse*cooked[j]-base);
            q+=opened*phase*(moist[j]-q)*.41;
            q+=haze*(hazeColor[j]-q);
            c[j]=float(std::min(1.,q*(1-brown*(1-.72*opened)*burn[j])*(1-.048*wet)));
        }
        color[k]={c[0],c[1],c[2]};
        rough[k]=float(std::clamp((p[6]+phase*(.190-.084*lipid+.019*ridge)+.221*dry)*(1.-.772*wet)+.017*wet-.130*opened,.049,.84));
        T[k]=float(data[3]);
        // Keep data from this interpolation hot. The pigment and peeled lip
        // both use the same four cells on the vertex's own side of the seam.
        if(optics){
            const int i=k;
            const auto p=optics+4*i;
            const auto v=map+12;
            const auto w=weights+10*i;
            double fixed=0.,loss=0.;
            for(int j=0;j<4;j++){
                const double a=w[2*j]+w[2*j+1];
                fixed+=a*cell[5*v[j]];loss+=a*cell[5*v[j]+1];
            }
            color[i]={float(color[i].x*(1.-fixed*(1.-p[0]))),
                    float(color[i].y*(1.-fixed*(1.-p[1]))),
                    float(color[i].z*(1.-fixed*(1.-p[2])))};
            rough[i]=float(std::clamp(rough[i]*(1.-fixed*(1.-p[3])*(1.-.38*loss)),.055,.78));
            if(!profile)continue;
            {
                const double d=shift[i], mag=std::abs(d);
                if(mag<=2.e-6)continue;
                const double *p=profile+6*i;
                double peel=fixed*fixed*p[d>0?0:1]*(-std::expm1(-mag/.00048));
                points[i].z+=mag*peel*p[d>0?2:3];
                double fresh[3]={.70+.30*p[4],.133+.60*p[4],.058+.57*p[4]};
                double dry=1.-std::clamp(1.-loss,0.,1.);
                for(int j=0;j<3;j++){
                    fresh[j]+=dry*(1.-fresh[j])*.19;
                    auto &c=(&color[i].x)[j];
                    c+=peel*(fresh[j]-c);
                }
                rough[i]+=peel*(.064+.24*loss+.077*p[5]-rough[i]);
            }
        }
    }
    if(nfaces==0)return;
    int result=0;
    for(int j=0;j<nfaces;j++){
        const int *f=faces+3*j;
        if(interior[j] && std::max({std::abs(shift[f[0]]),std::abs(shift[f[1]]),std::abs(shift[f[2]])})<=2.e-6)continue;
        std::copy_n(f,3,visible+3*(result++));
    }
    *length=result;
}

extern "C" void smooth(int n,int nf,const int *tri,const V3 *p,const int *weld,V3 *out) {
    std::vector<V3> sums(n,{0,0,0});
    for (int j=0;j<nf;j++){
        int a=tri[3*j], b=tri[3*j+1], c=tri[3*j+2];
        V3 v=(p[b]-p[a]).cross(p[c]-p[a]).normal();
        for(int k=0;k<3;k++){
            int i=weld[tri[j*3+k]];
            sums[i]=sums[i]+v;
        }
    }
    for(int i=0;i<n;i++){
        V3 v=sums[weld[i]];
        out[i]=v.dot(v)>1.e-20f?v.normal():V3{0,0,1};
    }
}

// Group the newly exposed vertices in one pass, using exactly the old
// float32 micrometre bins. Only equality matters for normal accumulation.
// A group's first vertex supplies its slot, independent of face ordering.
extern "C" void weld_surface(int count,const int *ids,const V3 *p,int *weld){
    struct Entry {uint64_t key; int slot;};
    thread_local std::vector<Entry> bins;
    size_t size=1;
    while(size<2*size_t(count))size*=2;
    bins.assign(size,{0,-1});
    auto coord=[](float a){return uint64_t(std::nearbyint((a+.5f)*1.e6f));};
    for(int j=0;j<count;j++){
        int i=ids[j];
        V3 v=p[i];
        auto k=(coord(v.x)<<42)+(coord(v.y)<<21)+coord(v.z);
        auto mix=(k^(k>>31))*0x9e3779b97f4a7c15ULL;
        size_t b=(mix^(mix>>32))&(size-1);
        while(bins[b].slot>=0 && bins[b].key!=k)b=(b+1)&(size-1);
        if(bins[b].slot<0)bins[b]={k,j};
        weld[i]=bins[b].slot;
    }
}

// Only referenced faces contribute to shading. At every exposure compare
// the new physical positions to the unmodified float32 display buffer.
// A single moved coordinate requires fresh smoothing of the entire cut.
extern "C" int refresh_normals(int n, int nf, int visible, const int *tri,
        const V3 *p,const int *weld,V3 *out,const int *ids,const V3 *previous) {
    if(previous){
        int j=0;
        while(j<visible){
            V3 a=p[ids[j]], b=previous[j];
            if(a.x!=b.x || a.y!=b.y || a.z!=b.z)break;
            ++j;
        }
        if(j==visible)return 0;
    }
    thread_local std::vector<V3> sums;
    sums.assign(n,{0,0,0});
    for(int j=0;j<nf;j++){
        int a=tri[3*j], b=tri[3*j+1], c=tri[3*j+2];
        V3 v=(p[b]-p[a]).cross(p[c]-p[a]).normal();
        for(int k=0;k<3;k++){
            int i=weld[tri[j*3+k]];
            sums[i]=sums[i]+v;
        }
    }
    for(int j=0;j<visible;j++){
        int i=ids[j];V3 v=sums[weld[i]];
        out[i]=v.dot(v)>1.e-20f?v.normal():V3{0,0,1};
    }
    return 1;
}

// Perspective registration to an external pinhole camera. K uses pixel-centre
// indices. Sample exactly the RGB rays (4j+2,4i+2). Preserve nearest positive z.
extern "C" void rays(int w,int h,int n,int nf,int id,const int *faces,const V3 *p,
    const float *T,const int *tissue,const int *piece,const float *matrix,float *out){
    thread_local std::vector<V3> screen; screen.resize(n);
    for(int j=0;j<n;j++){
        float q[3];
        for(int k=0;k<3;k++){
            auto r=matrix+k*4;
            q[k]=r[0]*p[j].x+r[1]*p[j].y+r[2]*p[j].z+r[3];
        }
        float inv=q[2]>.0001f?1/q[2]:0;
        screen[j]={(q[0]*inv-2)*.25f,(q[1]*inv-2)*.25f,inv};
    }
    for(int j=0;j<3*nf;j+=3){
        int ia=faces[j],ib=faces[j+1],ic=faces[j+2];
        auto a=screen[ia],b=screen[ib],c=screen[ic];
        if(!a.z||!b.z||!c.z)continue;
        V3 B=b-a, C=c-a;
        float det=B.x*C.y-B.y*C.x;
        if(std::abs(det)<1.e-12f)continue;
        int x0=std::max(0,int(std::ceil(std::min({a.x,b.x,c.x}))));
        int x1=std::min(w-1,int(std::floor(std::max({a.x,b.x,c.x}))));
        int y0=std::max(0,int(std::ceil(std::min({a.y,b.y,c.y}))));
        int y1=std::min(h-1,int(std::floor(std::max({a.y,b.y,c.y}))));
        if(x0>x1||y0>y1)continue;
        // Thin projected bars and rolled lips occupy only a small part
        // of their axis-aligned boxes. Intersect all three half-planes
        // conservatively on each scanline before exact barycentric tests.
        // Keep the original arithmetic, winding and nearest-depth tie order.
        const bool broad=(x1-x0)>12;
        const double sign=det<0.f?-1.:1.;
        const double eps=broad?8.e-6*(1.+std::abs(det)+
                std::max(std::abs(x0-a.x),std::abs(x1-a.x))*(std::abs(B.y)+std::abs(C.y))+
                std::max(std::abs(y0-a.y),std::abs(y1-a.y))*(std::abs(B.x)+std::abs(C.x))):0.;
        for(int y=y0;y<=y1;y++){
            int l=x0, r=x1;
            if(broad){
                double left=x0,right=x1;
                const double dy=double(y)-a.y;
                auto clip=[&](double slope,double value){
                    if(std::abs(slope)<1.e-10)return;
                    double cut=double(a.x)-(value+eps)/slope;
                    if(slope>0.)left=std::max(left,cut);
                    else right=std::min(right,cut);
                };
                clip(sign*C.y,-sign*dy*C.x);
                clip(-sign*B.y,sign*dy*B.x);
                clip(sign*(double(B.y)-C.y),std::abs(det)+sign*dy*(double(C.x)-B.x));
                if(left>right)continue;
                l=std::max(l,int(left));
                r=std::min(r,1+int(right));
            }
            for(int x=l;x<=r;x++){
            float u=((x-a.x)*C.y-(y-a.y)*C.x)/det;
            float v=((y-a.y)*B.x-(x-a.x)*B.y)/det;
            float s=1-u-v;
            if(u<0||v<0||s<0)continue;
            s*=a.z;u*=b.z;v*=c.z;
            float z=1/(s+u+v);
            auto r=out+(y*w+x)*5;
            if(z>=r[0])continue;
            int k=(u>v&&u>s)?ib:(v>s?ic:ia);
            r[0]=z;r[1]=z*(s*T[ia]+u*T[ib]+v*T[ic]);
            r[2]=float(id);r[3]=tissue?float(tissue[k]):-1;
            r[4]=piece?float(piece[k]):-1;
            }
        }
    }
}

extern "C" void sample_T(int n,const int *lookup,const double *weights,const double *C,float *out,const int *ids) {
    for(int idx=0;idx<n;idx++){
        const int i=ids?ids[idx]:idx;
        double t=0.;
        for(int j=0;j<8;j++)t+=weights[10*i+j]*C[lookup[16*i+j]];
        out[i]=float(t);
    }
}

// Preserve each crystal's rigid prism in the current support tangent frame.
extern "C" void crystals(int n,const V3 *fish,const float *C,const int *face,const double *w,
  const double *local,const double *localNormal,double *p,double *t,V3 *normal,
  const V3 *tissue,const double *through,double *grainColor){
    for(int i=0;i<n;i++) {
        const int *q=face+3*i; const double *b=w+3*i;
        const V3 a=fish[q[0]],u=fish[q[1]]-a,v=fish[q[2]]-a;
        const V3 N=u.cross(v).normal(),X=N.cross({0,1,0}).normal(),Y=N.cross(X);
        double temperature=0.,origin[3]={0,0,0};
        for(int j=0;j<3;j++){
            temperature+=b[j]*C[q[j]];
            for(int k=0;k<3;k++)origin[k]+=b[j]*(&fish[q[j]].x)[k];
        }
        // RGB reaches the camera through the current substrate and a finite
        // crystal thickness. Pepper remains opaque; salt transmits muscle color.
        double color[3];
        for(int k=0;k<3;k++){
            double sum=0.;
            for(int j=0;j<3;j++)sum+=b[j]*(&tissue[q[j]].x)[k];
            color[k]=sum;
        }
        for(int j=i*10;j<i*10+10;j++){
            const auto x=local+3*j, y=localNormal+3*j;
            for(int k=0;k<3;k++){
                grainColor[3*j+k]=std::clamp(through[4*j+k]+through[4*j+3]*color[k],.001,1.);
                p[3*j+k]=origin[k]+x[0]*(&X.x)[k]+x[1]*(&Y.x)[k]+x[2]*(&N.x)[k];
                (&normal[j].x)[k]=float(y[0]*(&X.x)[k]+y[1]*(&Y.x)[k]+y[2]*(&N.x)[k]);
            }
            t[j]=temperature;
        }
    }
}

// Copy only currently referenced vertices into the rendering buffer. Authoritative
// volumes, dormant seams and their momentary temperatures stay in the solver.
extern "C" void visible_buffer(int n,const int *ids,
    const V3 *positions,const V3 *normals,const V3 *colors,const float *roughness,const float *temperature,
    V3 *p,V3 *normal,V3 *color,float *rough,float *C) {
    for (int i=0;i<n;++i) {
        int j=ids[i];
        if(p){p[i]=positions[j];normal[i]=normals[j];}
        color[i]=colors[j];
        rough[i]=roughness[j];C[i]=temperature[j];
    }
}

// Keep RGB byte-exact. NumPy's elementwise conversion of strided CPU buffers
// is several times slower than a local linear pass through native RGBA bytes.
extern "C" void unpack_rgba(int n,const unsigned char *rgba,unsigned char *rgb){
    for(int j=0;j<n;j++){
        rgb[3*j]=rgba[4*j];
        rgb[3*j+1]=rgba[4*j+1];
        rgb[3*j+2]=rgba[4*j+2];
    }
}

// Resolve measured rays and tissue labels in a single pass. The optical centre
// of each thermal pixel is fixed at (4*x+2,4*y+2) in the native camera.
extern "C" void resolve_ct(const float *pred,const float *measured,const short *food,
      unsigned short *ck,short *ids,float *z,double *stats){
    int projected=0,accepted=0,rejected=0;
    double residual=0.,maximum=0.;
    for(int i=0;i<288*162;i++){
        const float *p=pred+i*5;
        float dz=std::abs(measured[i]-p[0]);
        bool candidate=std::isfinite(p[0]);
        projected+=int(candidate);
        bool valid=candidate&&std::isfinite(measured[i])&&measured[i]>0.f&&double(dz)<=.0015;
        if(valid&&food&&((p[2]>=8.f&&p[2]<=11.f)||food[i]>0)&&food[i]!=p[2]){
            valid=false;
            ++rejected;
        }
        if(valid){
            ++accepted;
            residual+=double(dz);
            maximum=std::max(maximum,double(dz));
            const float kelvin=p[1]+273.15f;
            ck[i]=(unsigned short)std::nearbyint(kelvin*100.f);
            z[i]=p[0];
            for(int n=0;n<3;n++)ids[i*3+n]=(short)p[2+n];
        }else{
            ck[i]=0;z[i]=INFINITY;
            ids[3*i]=ids[i*3+1]=ids[i*3+2]=0;
        }
    }
    stats[0]=projected;stats[1]=accepted;stats[2]=rejected;
    stats[3]=residual;stats[4]=maximum;
}

// Register a camera's entire physical scene under a single Python-to-native
// transition. The task keeps every array alive until this call returns.
#include <cstdint>
extern "C" void register_scene(int n,const uintptr_t *args) {
    for(int j=0;j<n;j++){
        auto row=args+j*10;
        rays(288,162,int(row[0]),int(row[1]),int(row[2]),
             (const int *)row[3],(const V3 *)row[4],(const float *)row[5],
             (const int *)row[6],(const int *)row[7],(const float *)row[8],(float *)row[9]);
    }
}

// One complete explicit 03C4 material step on all cells, equivalent to
// Fillet.step. Do not collapse any axes, seam resistance or moisture terms.
// Return arrays of per-cell heat transfers for independent SI accounting.
extern "C" void volume_step(int a,int b,int c,double dt,double air,double ceramic,
        double h,double ambient4,double **v,const double *gap) {
    int s=b*c,n=a*s;
    auto t=v[0],phase=v[1],dry=v[2],evap=v[3],drip=v[4],fat=v[5],brown=v[6];
    auto g0=v[7],g1=v[8],g2=v[9],interface_area=v[10],outer=v[11];
    auto base=v[12],area=v[13],R=v[14],cap=v[15],water0=v[16],fat0=v[17];
    auto oil=v[18],lemon=v[19],salt=v[20],pepper=v[21],q=v[22],free=v[23];
    auto support=v[24],conv=v[25],latent=v[26],energy=v[27],vapor=v[28];
    std::copy_n(outer,n,free);
    std::fill_n(q,n,0.);
    // Pairwise transfers are conservative. Match forward and reverse pass
    // order of the corresponding array slices.
    for(int i=n-s-1;i>=0;--i){
        double flow=(t[i+s]-t[i])*g0[i];
        q[i]+=flow;q[i+s]-=flow;
    }
    for(int i=0;i<a;i++){
        for(int j=s-c-1;j>=0;--j){
            int k=i*s+j, l=i*(s-c)+j;
            double open=interface_area[l]*std::clamp(gap[l]/.003,0.,1.);
            free[k]+=open;free[k+c]+=open;
            double flow=(t[k+c]-t[k])*g1[l]/(1.+gap[l]/.00045);
            q[k]+=flow;q[k+c]-=flow;
        }
    }
    for(int i=0;i<a*b;i++)for(int j=c-2;j>=0;--j){
        int k=i*c+j;
        double flow=(t[k+1]-t[k])*g2[i*(c-1)+j];
        q[k]+=flow;q[k+1]-=flow;
    }
    for(int i=0;i<a*b;i++){
        int k=i*c;
        support[i]=base[i]*(std::isnan(ceramic)?12.*(air-t[k]):68.*(ceramic-t[k]));
        double shield=1.-.49*std::min(oil[i]/(area[i]*.18),1.);
        double addition=oil[i]*1980.+lemon[i]*4180.+salt[i]*855.+pepper[i]*1520.;
        for(int j=0;j<c;j++,k++){
            double cp=cap[k]+(j==c-1?addition:0.);
            conv[k]=free[k]*(h*(air-t[k])+.92*5.6703744e-8*(ambient4-std::pow(t[k]+273.15,4.)));
            q[k]+=conv[k];
            if(!j)q[k]+=support[i];
            double remaining=std::max(0.,water0[k]-evap[k]-drip[k]);
            double loss=std::min(.97*remaining,dt*free[k]*(j==c-1?shield:1.)*
                     std::pow(std::max(0.,(t[k]-37.)/60.),2.2)*.00105);
            double available=std::max(0.,remaining-loss-.095*water0[k]);
            double excess=std::max(0.,(t[k]-99.8)*cp+q[k]*dt-loss*2260000.);
            double boiled=std::min(available,excess/2260000.);
            if(!j)vapor[i]=std::min(boiled,std::max(0.,support[i])*(dt/2260000.));
            loss+=boiled;evap[k]+=loss;
            latent[k]=loss*2260000.;energy[k]=q[k]*dt-latent[k];
            t[k]+=energy[k]/cp;
            double rate=.011*std::pow(std::clamp((t[k]-41.)/16.,0.,4.),2.5);
            double x=(1.-phase[k])*(-std::expm1(-rate*dt));
            phase[k]+=x;
            drip[k]+=std::min(remaining-loss,x*.054*water0[k]);
            fat[k]+=(fat0[k]*.38-fat[k])*(-std::expm1(-dt*std::max(t[k]-36.,0.)*.000045));
            dry[k]=(evap[k]+drip[k])/water0[k];
            if(free[k]>0.){
                double head=std::max(0.,(conv[k]-latent[k]/dt)/free[k])*R[k];
                double skin=t[k]+std::min(std::max(0.,air-t[k]),head);
                double rate=.00026*std::max(skin-98.,0.)*std::clamp((dry[k]-.31)/.62,0.,1.);
                brown[k]+=(1.-brown[k])*(-std::expm1(-dt*rate));
            }
        }
    }
}

// Same four-cell hydration and pigment interpolation as fibrils.flesh.
// The local strand and colour coefficients are fixed in material space.
// Always evaluate both mutable fields from this exposure's cell_data.
// Face order must stay identical for RTX and the thermal nearest-depth tie.
// Compact only after testing each interior triangle against the measured gap.
extern "C" int compact_faces(int n,int nf,const int *tri,int *ids,int *out){
    thread_local std::vector<int> index;
    index.assign(n,-1);
    for(int j=0;j<3*nf;j++)index[tri[j]]=0;
    int used=0;
    for(int j=0;j<n;j++)if(index[j]==0){index[j]=used;ids[used++]=j;}
    for(int j=0;j<3*nf;j++)out[j]=index[tri[j]];
    return used;
}

// Conservative 109 x 81 tray film. Reuse workspace, evaluate both face
// gradients before touching the old heights, and keep closed basin edges.
extern "C" int tray_flux(int nx,int ny,double dx,double dt,double rho,double nu,double sigma,
 const double *gravity,const unsigned char *basin,const double *bed,const double *tangent,
 const double *distance,double *z,double *scratch){
    int n=nx*ny,limited=0;
    auto stress=scratch,phi=scratch+n,rate=scratch+2*n;
    std::fill_n(stress,n,0.);
    std::fill_n(rate,n,0.);
    auto edges=[&](auto apply){
        for(int a=0;a<2;a++){
            int stride=a?1:ny;
            for(int i=0;i<n-stride;i++){
                int j=i+stride;
                if((!a||j%ny)&&basin[i]&&basin[j])apply(a,i,j);
            }
        }
    };
    edges([&](int,int i,int j){
        double inc=z[j]-z[i];stress[i]+=inc;stress[j]-=inc;
    });
    double length=std::sqrt(sigma/(rho*9.81));
    for(int i=0;i<n;i++){
        double lift=length*std::max(0.,.16-tangent[i])*std::exp(-distance[i]/length);
        phi[i]=gravity[2]*(z[i]+bed[i]-lift)+sigma*stress[i]/(rho*(dx*dx));
    }
    edges([&](int a,int i,int j){
        double grad=gravity[a]+(phi[j]-phi[i])/dx;
        int r=grad>0?j:i;
        double threshold=9.81*tangent[r]*std::max(0.,1.-z[r]/.000074);
        double drive=std::copysign(std::max(0.,std::abs(grad)-threshold),grad);
        double mean=.5*(z[i]+z[j]);
        double move=(mean*mean*drive/(3.*nu))*(dt/dx);
        limited+=std::abs(move)>.21;
        double flux=std::clamp(move,-.21,.21)*(move>=0?z[i]:z[j]);
        rate[i]-=flux;rate[j]+=flux;
    });
    for(int i=0;i<n;i++)z[i]+=rate[i];
    return limited;
}

// Bounded detail for the renderer only. Compare the current solution against
// the last submitted cut, never against the last uncommitted increment. Full
// precision for a new coating, fracture or topology, and for every temperature.
// Coordinate tolerance is below 1/100 of a close RGB pixel. Keep the crystals,
// normals and thermal triangles on exactly the same geometry seen by Hydra.
extern "C" void render_detail(int n,const int *ids,V3 *xyz,V3 *rgb,float *rough,
        const V3 *prior,const V3 *albedo,const float *finish,float *residual) {
    float pos2=0, color=0, gloss=0;
    for(int i=0;i<n;++i) {
        const int j=ids[i];
        V3 d=xyz[j]-prior[i], c=rgb[j]-albedo[i];
        pos2=std::max(pos2,d.dot(d));
        color=std::max({color,std::abs(c.x),std::abs(c.y),std::abs(c.z)});
        gloss=std::max(gloss,std::abs(rough[j]-finish[i]));
    }
    const bool same_shape=pos2<=4.e-14f;
    const bool same_finish=color<=1.f/4096 && gloss<=1.f/8192;
    residual[0]=same_shape?std::sqrt(pos2):0;
    residual[1]=same_finish?color:0;
    residual[2]=same_finish?gloss:0;
    residual[3]=same_finish;
    if(!same_shape && !same_finish)return;
    for(int i=0;i<n;++i) {
        const int j=ids[i];
        if(same_shape)xyz[j]=prior[i];
        if(same_finish){rgb[j]=albedo[i];rough[j]=finish[i];}
    }
}

// All three existing streams use independent RFC 1950 records. The single
// writer owns these descriptors. No Python callbacks or GIL reacquisition
// between the three writev calls. All source arrays live until return.
#include <sys/uio.h>
#include <unistd.h>
#include <libdeflate.h>
#include <cstring>
extern "C" int write_exposure(const int *fd,const uintptr_t *planes,int64_t *offset) {
    const int ends[]={4,5,6};
    int k=0;
    for(int f=0;f<3;f++){
        offset[f]=lseek(fd[f],0,SEEK_CUR);
        if(offset[f]<0)return -1;
        unsigned char head[]={0,0,0,0,0x78,1},tail[4],headers[64][5];
        iovec parts[130]={{head,sizeof(head)}};
        uint32_t size=6, adler=1;
        int blocks=0;
        for(;k<ends[f];++k) {
            auto p=reinterpret_cast<unsigned char*>(planes[2*k]);
            size_t n=planes[2*k+1];
            if(!p||!n||n>4000000)return -2;
            adler=libdeflate_adler32(adler,p,n);
            while(n){
                if(blocks==64)return -3;
                uint16_t amt=std::min(n,size_t(65535)), inv=~amt;
                auto b=headers[blocks];
                b[0]=(k+1==ends[f] && n==amt);
                std::memcpy(b+1,&amt,2);std::memcpy(b+3,&inv,2);
                parts[2*blocks+1]={b,5};
                parts[2*blocks+2]={p,amt};
                ++blocks;
                p+=amt;n-=amt;size+=amt+5;
            }
        }
        std::memcpy(head,&size,4); // tyu is little endian
        for(int i=0;i<4;i++)tail[i]=adler>>(24-i*8);
        parts[2*blocks+1]={tail,4};
        if(writev(fd[f],parts,2*blocks+2)!=ssize_t(size+4))return -4;
    }
    return 0;
}
