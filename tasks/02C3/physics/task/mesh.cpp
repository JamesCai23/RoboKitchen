// Rendering only. Same full lattice, relief equation, quad split, winding and vertices.
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
struct V { float x,y,z; };
struct D { double x,y,z; };
extern "C" void stats(int n, const V* x, int m, const int* f, V* bounds, V* normal, D* tmp){
    V lo=x[0],hi=x[0];
    for(int i=1;i<n;i++){
        lo.x=min(lo.x,x[i].x);lo.y=min(lo.y,x[i].y);lo.z=min(lo.z,x[i].z);
        hi.x=max(hi.x,x[i].x);hi.y=max(hi.y,x[i].y);hi.z=max(hi.z,x[i].z);
    }
    bounds[0]=lo;bounds[1]=hi;
    if(!normal)return;
    fill_n(tmp,n,D{});
    for(int i=0;i<m;i++,f+=4){
        V a=x[f[0]],b=x[f[1]],c=x[f[2]],d=x[f[3]];
        V u{c.x-a.x,c.y-a.y,c.z-a.z},v{d.x-b.x,d.y-b.y,d.z-b.z};
        V h{u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x};
        for(int j=0;j<4;j++){
            auto& q=tmp[f[j]];q.x+=h.x;q.y+=h.y;q.z+=h.z;
        }
    }
    for(int i=0;i<n;i++){
        D q=tmp[i];
        double s=1./max(1.e-15,sqrt(q.x*q.x+q.y*q.y+q.z*q.z));
        normal[i]={float(q.x*s),float(q.y*s),float(q.z*s)};
    }
}
inline double sp(double a,double b){return copysign(pow(abs(a),b),a);}
inline double noise(double x,double y,double z){
    double a=328*x-177*y+263*z+.68*sin(614*y+78*z);
    double b=150*x+395*y-139*z+.42*sin(618*x-539*z);
    double c=814*x+1174*y+331*z+.75*sin(589*y+745*z);
    double d=1052*x-876*y-835*z+.61*cos(932*x+83*y);
    return .00145*sp(sin(a)*cos(b),.63)+.00086*sin(1.85*b+.32*cos(c))*cos(1.8*a)
        +.00065*sp(sin(c+.26*d)*cos(d),.58)+.00047*sin(1.71*c-1.23*d)*sin(.58*c+d)
        +.00032*cos(2.17*c-.71*b)*cos(2.07*d-.55*a);
}
extern "C" void relief(int n,const D* p,double* out){
    #pragma omp simd
    for(int i=0;i<n;++i) out[i]=noise(p[i].x,p[i].y,p[i].z);
}
// Same pinned wall, advected ridges and liquid slope as at the garnish sites.
extern "C" void emulsion(int n,D* top,double h,double tx,double ty,double radius,
                         double ox,double oy,double mix,double amplitude){
    #pragma omp simd
    for(int i=0;i<n;i++){
        const double u=top[i].x,v=top[i].y,r=sqrt(u*u+v*v)/radius;
        const double x=u-(1-r*r)*ox*1.9,y=v-(1-r*r)*oy*1.9;
        double a=atan2(y,x),q=sqrt((x+.003)*(x+.003)+(y-.004)*(y-.004));
        double t=sin(360*q-2*a+.57*sin(154*x+117*y));
        double grooves=(.00148*t+.00056*t*t*t)*min(1.,r*6)*(1-r*r*r*r);
        double folded=.0014*sin(147*x-57*y+.81*cos(185*y))*cos(132*y+26*x);
        double coarse=.00077*sin(423*x+235*y)*cos(332*y-118*x)+.00035*cos(765*x-403*y)*sin(856*y+111*x);
        double mousse=.00014*sin(1361*x-1132*y)*cos(1622*y);
        top[i].z=h+u*tx+v*ty+amplitude*(.0019*exp((r-1)*31)
                    +(1-.83*r*r*r*r*r)*(folded+coarse+mousse+mix*grooves));
    }
}
inline double sample(const double* f,int i,double u,double v){
    return (1-v)*((1-u)*f[i]+u*f[i+1])+v*((1-u)*f[i+33]+u*f[i+34]);
}
extern "C" void bed(int n,const double* geom,const int* cell,const double* J,const double* beat,const double* dent,
                    double h,double sx,double sy,double ax,double ay,double press,double* out){
    #define Q(col) geom[(col)*n+i]
    #pragma omp simd
    for(int i=0;i<n;i++){
        const double u=Q(0),v=Q(1);
        const int ij=cell[i];
        double work=sample(J,ij,u,v),energy=sample(beat,ij,u,v),indent=sample(dent,ij,u,v);
        double top=.032+(1-exp(-energy/.0018))*Q(2)-indent;
        top+=(Q(3)-top)*(1-exp(-work/.00072));
        top+=.72*noise(Q(4),Q(5),top-.016);
        double x=Q(6)+Q(8)*min(1.,max(0.,(ax-Q(10))/.002));
        double y=Q(7)+Q(9)*min(1.,max(0.,(ay-Q(10))/.002));
        double z=top*Q(11)-h;
        double texture=.72*noise(x+sx,y+sy,z);
        out[i]=(x+texture*Q(12))*(1-press)+Q(14)*press;
        out[i+n]=(y+texture*Q(13))*(1-press)+Q(15)*press;
        out[i+n*2]=z*(1-press)+(Q(16)*h+Q(17))*press;
    }
    #undef Q
}
extern "C" void strands(const D* v, int n, int stride,const int* idx,const D* uv, D* out){
    for(int i=0;i<n;i++){
        auto p=v+idx[i];D a=p[0],b=p[1],c=p[stride],d=p[stride+1];
        auto blend=[](D a,D b,double t){return D{a.x*(1-t)+b.x*t,a.y*(1-t)+b.y*t,a.z*(1-t)+b.z*t};};
        D l=blend(a,c,uv[i].y),r=blend(b,d,uv[i].y);
        D u{r.x-l.x,r.y-l.y,r.z-l.z},w{c.x-a.x,c.y-a.y,c.z-a.z};
        D q{u.y*w.z-u.z*w.y,u.z*w.x-u.x*w.z,u.x*w.y-u.y*w.x};
        double s=uv[i].z/max(1.e-12,sqrt(q.x*q.x+q.y*q.y+q.z*q.z));
        out[i]={l.x+u.x*uv[i].x+q.x*s,l.y+u.y*uv[i].x+q.y*s,l.z+u.z*uv[i].x+q.z*s};
    }
}
extern "C" void curds(int n,const double* X,const double* Y,const double* J,const double* beat,const double* dent,
                       double* out){
    #pragma omp simd
    for(int i=0;i<n;i++){
        double x=X[i],y=Y[i];
        double u=clamp(16+x*200,0.,31.99999),v=clamp(16+y*200,0.,31.99999);
        int ij=int(u)+33*int(v);
        u-=int(u);v-=int(v);
        double h=.032+(1-exp(-sample(beat,ij,u,v)/.0018))*.0017*sin(207*y+58*x)*cos(99*x)-sample(dent,ij,u,v);
        double r=(x*x+y*y)/(.071*.071);
        double pile=.047-.008*r+.0031*sin(102*x+48*y)*cos(145*y-17*x)
                    +.00165*cos(256*x-301*y)+.0014*sin(433*y+173*x)*cos(390*x-229*y)
                    +.00086*sin(813*x-667*y)*sin(486*x+511*y);
        h+=(pile-h)*(1-exp(-sample(J,ij,u,v)/.00072));
        out[i]=h+.72*noise(x,y,h-.016);
    }
}
// Local fold only. P and start are independently integrated samples, not endpoints.
extern "C" void bend(int n,const D* ripped,const D* raw,const double* state,D* out){
    double curl=state[0],q=state[1];
    double s=sin(.2+.56*curl),c=cos(.2+.56*curl),a=sin(state[2]),b=cos(state[2]);
    for(int i=0;i<n;i++){
        D v=ripped[i];
        double x=.76*v.x,y=1.25*v.y+.002*sin(119*v.x+state[3])*(.8+.2*curl);
        double z=.93*v.z+curl*.0026*(v.x/.023)*(v.x/.023);
        double yp=y*c-z*s;
        out[i]={state[4]+(1.-q)*(raw[i].x-state[7])+q*(x*b-yp*a),
                state[5]+(1.-q)*(raw[i].y-state[8])+q*(x*a+yp*b),
                max(state[10],state[6]+(1.-q)*(raw[i].z-state[9])+q*(y*s+z*c))};
    }
}

// Partition a changing shell once. Source face and vertex order are preserved,
// including shared vertices within each roast level (used by smooth normals).
extern "C" void patch_index(int nf,int nv,const int* faces,const int* level,
    const uint8_t* occupied,int* ids,int* polys,int* vo,int* fo,int* lut){
    fill_n(lut,13*nv,-1);
    int count[13]={};
    for(int i=0;i<nf;i++) if(occupied[i]){
        int k=level[i];
        ++count[k];
        for(int j=0;j<4;j++) lut[k*nv+faces[4*i+j]]=0;
    }
    vo[0]=fo[0]=0;
    int next[13];
    for(int k=0;k<13;k++){
        int n=0;
        for(int j=0;j<nv;j++){
            int& idx=lut[k*nv+j];
            if(idx==0){ids[vo[k]+n]=j;idx=n++;}
        }
        vo[k+1]=vo[k]+n;
        next[k]=fo[k];
        fo[k+1]=fo[k]+count[k];
    }
    for(int i=0;i<nf;i++) if(occupied[i]){
        int k=level[i],p=next[k]++;
        for(int j=0;j<4;j++)polys[4*p+j]=lut[k*nv+faces[4*i+j]];
    }
}

// Transform only present grains, preserving their individual slope and vertex order.
extern "C" void grain_mesh(int n,const D* v,const double* slope,const int* group,
    const uint8_t* live,double dry,const double* R,const D* pos,V* out,int* off){
    int count[13]={},next[13];
    for(int i=0;i<n;i++)if(live[i])++count[group[i]];
    off[0]=0;
    for(int k=0;k<13;k++){
        next[k]=off[k];
        off[k+1]=off[k]+24*count[k];
    }
    for(int i=0;i<n;i++)if(live[i]){
        int& idx=next[group[i]];
        for(int p=24*i;p<24*(i+1);p++){
            D q=v[p];
            q.z+=dry*slope[p];
            out[idx++]={float(q.x+pos->x),float(q.y*R[4]+q.z*R[7]+pos->y),
                         float(q.y*R[5]+q.z*R[8]+pos->z)};
        }
    }
}

// Render-only material mapping. The same vertices, wet septum, torn face,
// and fibres as the individual kernels above, batched across one loin.
extern "C" void muscle_batch(int count,int n,const D* rest,const D* ripped,const double* params,
                    const int* membrane,int nm,const int* sites,const D* uv,int ns,
                    const int* faces,int nf,const int* mf,int mn,const int* sf,int sn,
                    D* work,V* xyz,V* normal,V* bounds,D* tmp){
    int stride=n+nm+ns;
    for(int i=0;i<count;i++){
        auto p=params+16*i;
        auto a=work+i*stride;
        auto src=rest+i*n;
        for(int j=0;j<n;j++){
            a[j]={src[j].x*p[11]+p[12],src[j].y*p[11]+p[13],max(p[15],src[j].z*p[11]+p[14])};
        }
        if(ripped) bend(n,ripped+i*n,a,p,a);
        for(int j=0;j<nm;j++){
            a[n+j]=a[membrane[j]];
            a[n+j].y+=.000071;
        }
        if(ns)strands(a+23*23,ns,23,sites+i*ns,uv+i*ns,a+n+nm);
        auto b=xyz+i*stride;
        auto norm=normal+i*stride;
        for(int j=0;j<stride;j++)b[j]={float(a[j].x),float(a[j].y),float(a[j].z)};
        stats(n,b,nf,faces,bounds+6*i,norm,tmp);
        stats(nm,b+n,mn,mf,bounds+6*i+2,norm+n,tmp);
        if(ns)stats(ns,b+n+nm,sn,sf,bounds+6*i+4,norm+n+nm,tmp);
    }
}
