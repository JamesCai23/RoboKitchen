// Perspective-correct projection based on 07C3 108. Keep the winning triangle
// and material interpolation and independently gate with the live RTX depth.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
struct V {float x,y,z;};
extern "C" void bounds(int n,const V* p,V* ext) {
    V a=p[0],b=a;
    for(int i=1;i<n;i++) {
        a.x=min(a.x,p[i].x);a.y=min(a.y,p[i].y);a.z=min(a.z,p[i].z);
        b.x=max(b.x,p[i].x);b.y=max(b.y,p[i].y);b.z=max(b.z,p[i].z);
    }
    ext[0]=a;ext[1]=b;
}
extern "C" void map_tri(int n,int m,const V* xyz,const int* face,const float* T,const uint16_t* id,
                       const float* P,float* depth,float* heat,uint16_t* label,int* tri,int offset){
    static thread_local vector<V> p;
    p.resize(n);
    for(int i=0;i<n;i++){
        V v=xyz[i];
        auto dot=[&](int k){return P[k]*v.x+P[k+1]*v.y+P[k+2]*v.z+P[k+3];};
        float z=dot(8);
        if(z<.009f){p[i]={0,0,-1};continue;}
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
            label[k]=id[a];tri[k]=offset+j;
        }
    }
}
// Same tessellation and random radii as Surface.beads, without three dense
// 4-D intermediate tensors. Accumulate in double before narrowing in meshes.
extern "C" void grains(int n,const double* p,const double* r,const double* yaw,const double* unit,
    const double* c,const double* t,const double* origin,const double* tilt,V* out,V* rgb,float* T){
    for(int i=0;i<n;++i){
        double a=cos(yaw[i]), b=sin(yaw[i]);
        V color={clamp(float(c[3*i]),0.f,1.f),clamp(float(c[3*i+1]),0.f,1.f),clamp(float(c[3*i+2]),0.f,1.f)};
        for(int j=0;j<30;++j){
            double x=r[i*3]*unit[3*j], y=r[i*3+1]*unit[3*j+1];
            double u=a*x-b*y+p[i*3]-origin[0], v=r[i*3+2]*unit[3*j+2]+p[i*3+2]-origin[2];
            *out++={float(origin[0]+u*tilt[0]+v*tilt[6]),float(b*x+a*y+p[i*3+1]),
                    float(origin[2]+u*tilt[2]+v*tilt[8])};
            *rgb++=color;
            *T++=float(t[i]);
        }
    }
}

// Keep all 30 samples of every kernel. The live liquid uptake, surface
// profile, thermal fraction and translation are evaluated for each frame.
extern "C" void bed_samples(int n, const double* u, const double* table,
    const double* origin, double height, double uptake, V* out, float* w) {
    double sx=.00335+.00154*uptake, sy=.00105+.00056*uptake, sz=.00095+.00049*uptake;
    for(int i=0;i<n;i++,table+=10) {
        double z=max(sz,max(0.,height*table[2]+table[3])*table[4]);
        float weight=float(z/max(.002,height));
        double X=table[0]+origin[0], Y=table[1]+origin[1], Z=z+origin[2];
        double a=table[5],b=table[6],rx=sx*table[7],ry=sy*table[8],rz=sz*table[9];
        for(int j=0;j<30;j++) {
            double x=rx*u[3*j],y=ry*u[3*j+1];
            *out++={float(a*x-b*y+X),float(b*x+a*y+Y),float(rz*u[3*j+2]+Z)};
            *w++=weight;
        }
    }
}

// Contact geometry stays in double precision. Keep NumPy's trigonometric
// samples, evaluate the same elliptical kernel at each local coordinate.
struct D {double x,y,z;};
extern "C" void column_grains(int n,const D* p,const D* r,const double* a,const double* b,const D* u,D* out){
    for(int k=0;k<n;k++)for(int j=0;j<30;j++){
        double x=u[j].x*r[k].x,y=u[j].y*r[k].y;
        *out++={a[k]*x-b[k]*y+p[k].x,b[k]*x+a[k]*y+p[k].y,u[j].z*r[k].z+p[k].z};
    }
}
extern "C" void footprint(int n,int m,const D* points,D* centers,double* radii,double* low){
    for(int i=0;i<n;i++,points+=m) {
        D a=points[0],b=a;
        for(int j=1;j<m;j++) {
            auto p=points[j];
            a.x=min(a.x,p.x); a.y=min(a.y,p.y); a.z=min(a.z,p.z);
            b.x=max(b.x,p.x); b.y=max(b.y,p.y); b.z=max(b.z,p.z);
        }
        D c={(a.x+b.x)*.5,(a.y+b.y)*.5,(a.z+b.z)*.5};
        centers[i]=c;
        low[i]=a.z;
        double max2=0;
        for(int j=0;j<m;j++) {
            double x=points[j].x-c.x,y=points[j].y-c.y;
            max2=max(max2,x*x+y*y);
        }
        radii[i]=sqrt(max2);
    }
}
extern "C" void reach(int n,int m,const int64_t* owner,const D* cent,const double* rad,
                      const double* ring,double* extent){
    for(int i=0;i<n;i++){
        double* row=extent+owner[i]*m;
        for(int j=0;j<m;j++){
            double x=cent[i].x-ring[2*j],y=cent[i].y-ring[2*j+1];
            row[j]=max(row[j],sqrt(x*x+y*y)+rad[i]);
        }
    }
}

// Radius query on the current patch vertices. Tile by contiguous piece
// to discard only samples outside the same 2.3 mm footprint as the tree.
extern "C" void canopy(int n,const D* p,int m,const double* xy,double* top){
    const double r=.0023;
    for(int i=0;i<m;i++)top[i]=-INFINITY;
    for(int a=0;a<n;a+=64) {
        int end=min(a+64,n);
        double x0=p[a].x,x1=x0,y0=p[a].y,y1=y0;
        for(int j=a+1;j<end;j++) {
            x0=min(x0,p[j].x);x1=max(x1,p[j].x);
            y0=min(y0,p[j].y);y1=max(y1,p[j].y);
        }
        for(int i=0;i<m;i++){
            const double x=xy[2*i],y=xy[2*i+1];
            if(x<x0-r||x>x1+r||y<y0-r||y>y1+r)continue;
            for(int j=a;j<end;j++){
                double dx=x-p[j].x,dy=y-p[j].y;
                if(dx*dx+dy*dy<=r*r)top[i]=max(top[i],p[j].z);
            }
        }
    }
}

// Column positions are solved in local doubles. Convert only the translated
// result, just as np.add(..., out=float32) did, in one contiguous pass.
extern "C" void place(int n,const D* pts,const D* origin,V* out) {
    const D t=*origin;
    for (int i=0;i<n;i++) {
        const D a=pts[i];
        out[i]={float(a.x+t.x),float(a.y+t.y),float(a.z+t.z)};
    }
}

// Evaluate each detached tissue on its current support. Each row holds the
// undeformed sample, contraction, base colour, colour change, absorbed spice
// and temperature weight. All coefficients and arithmetic are double.
extern "C" void tissue(int n,const double* a,const D* origin,const double* rot,
    double flake,double uptake,double mid,double fish,V* points,V* rgb,float* temp) {
    const D t=*origin;
    const double co=rot[0],si=rot[1];
    for (int j=0;j<n;j++,a+=16) {
        double x=a[0]+flake*a[3],y=a[1]+flake*a[4],z=a[2]+flake*a[5];
        points[j]={float(t.x+(x*co-y*si)),float(t.y+(x*si+y*co)),float(t.z+z)};
        auto shade=[&](int i) {
            return clamp(float((a[6+i]+flake*a[9+i])-uptake*a[12+i]),0.f,1.f);
        };
        rgb[j]={shade(0),shade(1),shade(2)};
        temp[j]=float(mid+(fish-mid)*a[15]);
    }
}

extern "C" void bounds24(int n, const double * __restrict tab,
                         double * __restrict hi, double * __restrict lo){
    for(int j=0;j<24;++j) hi[j]=lo[j]=tab[j];
    for(int i=1;i<n;++i){
        for(int j=0;j<24;++j){
            const double q=tab[24*i+j];
            hi[j]=q>hi[j]?q:hi[j];
            lo[j]=q<lo[j]?q:lo[j];
        }
    }
}
