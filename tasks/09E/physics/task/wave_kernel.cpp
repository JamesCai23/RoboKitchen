#include <algorithm>
#include <cmath>
#include <cstdint>

struct BasinGrid {
    int n, initialized;
    double radius, dx;
    const uint8_t *inside;
    float *h, *u, *v, *ux, *vy, *capillary, *last, *field, *scratch;
};

extern "C" void wave_cycle(BasinGrid *s, int count, const double *xy, const double *volume,
                           double depth, double dt, int pulse) {
    const int n=s->n, cells=n*n;
    const double dx=s->dx;
    float *field=s->field, *scratch=s->scratch;
    std::fill(field,field+cells,0.f);
    for (int i=0;i<count;++i) {
        const double x=std::clamp((xy[2*i]+s->radius)/dx,0.,n-1.0001);
        const double y=std::clamp((xy[2*i+1]+s->radius)/dx,0.,n-1.0001);
        const int col=int(x), row=int(y), p=row*n+col;
        const double fx=x-col, fy=y-row, mass=volume[i]/(dx*dx);
        field[p]+=float((1-fx)*(1-fy)*mass); field[p+1]+=float(fx*(1-fy)*mass);
        field[p+n]+=float((1-fx)*fy*mass); field[p+n+1]+=float(fx*fy*mass);
    }
    for (int p=0;p<cells;++p) if (!s->inside[p]) field[p]=0;
    for (int pass=0;pass<3;++pass) {
        for (int y=0;y<n;++y) for (int x=0;x<n;++x) {
            const int p=y*n+x;
            if (!s->inside[p]) {scratch[p]=0;continue;}
            const float h=field[p];
            float lap=0;
            if (x && s->inside[p-1]) lap+=field[p-1]-h;
            if (x<n-1 && s->inside[p+1]) lap+=field[p+1]-h;
            if (y && s->inside[p-n]) lap+=field[p-n]-h;
            if (y<n-1 && s->inside[p+n]) lap+=field[p+n]-h;
            scratch[p]=h+.125f*lap;
        }
        std::swap(scratch,field);
    }
    double sum=0; int wet=0;
    for (int p=0;p<cells;++p) if (s->inside[p]) {
        sum+=pulse?field[p]:field[p]-s->last[p];++wet;
    }
    const float mean=float(sum/wet);
    if (pulse || s->initialized) for (int p=0;p<cells;++p) if (s->inside[p])
        s->h[p]+=(pulse?field[p]:field[p]-s->last[p])-mean;
    if (pulse) return;
    s->initialized=1;
    for (int p=0;p<cells;++p) {
        s->last[p]=field[p];s->capillary[p]=std::min(.0019f,.17f*field[p]);
    }
    depth=std::clamp(depth,.006,.096);
    const int steps=std::max(1,int(std::ceil(dt*std::sqrt(9.81*depth)/(.60*dx))));
    const double span=dt/steps;
    const float damp=float(std::exp(-3.1*span)), pressure=float(9.81*span/dx), flux=float(span*depth/dx);
    for (int step=0;step<steps;++step) {
        for (int y=0;y<n;++y) for (int x=0;x<n-1;++x) {
            const int p=y*n+x, face=y*(n-1)+x;
            if (s->inside[p] && s->inside[p+1])
                s->u[face]=damp*s->u[face]-pressure*(s->h[p+1]-s->h[p]);
        }
        for (int p=0;p<cells-n;++p) if (s->inside[p] && s->inside[p+n])
            s->v[p]=damp*s->v[p]-pressure*(s->h[p+n]-s->h[p]);
        for (int y=0;y<n;++y) for (int x=0;x<n;++x) {
            const int p=y*n+x, f=y*(n-1)+x;
            const float left=x?s->u[f-1]:0, right=x<n-1?s->u[f]:0;
            const float bottom=y?s->v[p-n]:0, top=y<n-1?s->v[p]:0;
            s->h[p]+=flux*(left-right+bottom-top);
            if (step==steps-1) {
                s->ux[p]=.5f*(left+right);s->vy[p]=.5f*(bottom+top);
            }
        }
    }
}

// The wet counter stores volume in mL and advected heat in mL degrees C.
// Four shared faces per cell exchange flux simultaneously across the actual supports.
extern "C" void film_step(int ny, int nx, double dx, double ox, double oy,
                          double dt, const uint8_t *support, const double *bed,
                          const double *vessels, double *ml, double *energy,
                          double *dm, double *de, uint8_t *mobile) {
    int r0=ny, c0=nx, r1=0, c1=0;
    for (int r=0;r<ny;++r) for (int c=0;c<nx;++c) if (ml[r*nx+c]>1e-12) {
        r0=std::min(r0,r);r1=std::max(r1,r);c0=std::min(c0,c);c1=std::max(c1,c);
    }
    if (r0>r1 || c0>c1) return;
    r0=std::max(0,r0-2);r1=std::min(ny-1,r1+2);
    c0=std::max(0,c0-2);c1=std::min(nx-1,c1+2);
    for (int r=r0;r<=r1;++r) for (int c=c0;c<=c1;++c) {
        int a=r*nx+c;dm[a]=de[a]=0.;mobile[a]=support[a];
        const double x=ox+c*dx,y=oy+r*dx;
        for (int k=0;k<4 && mobile[a];++k) {
            double vx=x-vessels[2*k],vy=y-vessels[2*k+1],rad=k==0?.176:.065;
            if (vx*vx+vy*vy<=rad*rad) mobile[a]=0;
        }
    }
    const double height=1e-6/(dx*dx);
    for (int r=r0;r<=r1;++r) for (int c=c0;c<=c1;++c) {
        int a=r*nx+c;
        if (!mobile[a]) continue;
        for (int edge=0;edge<2;++edge) {
            if ((edge==0 && c==c1)||(edge==1 && r==r1)) continue;
            int b=a+(edge==0?1:nx);
            if (!mobile[b]) continue;
            double d=(ml[a]-ml[b])*height+bed[a]-bed[b];
            if (std::abs(d)<=.00013) continue;
            int src=d>=0?a:b;
            double h=ml[src]*height;
            double q=(1030.*9.81/(3.*.0038))*h*h*h*(d-std::copysign(.00013,d))*dt*1e6;
            q=std::clamp(q,-.22*ml[b],.22*ml[a]);
            double tq=q*(ml[src]>1e-15?energy[src]/ml[src]:21.5);
            dm[a]-=q;dm[b]+=q;de[a]-=tq;de[b]+=tq;
        }
    }
    for (int r=r0;r<=r1;++r) for (int c=c0;c<=c1;++c) {
        int a=r*nx+c;
        double temp=ml[a]>1e-15?energy[a]/ml[a]:21.5;
        ml[a]+=dm[a];energy[a]+=de[a]-dt*.020*ml[a]*(temp-21.5);
    }
}

extern "C" int steel_clear(int count,const double *cells,const double *rotation,
                           const double *origin,int rails,const double *bounds) {
    for (int i=0;i<count;++i) {
        const double *p=cells+3*i;
        double x=origin[0]+p[0]*rotation[0]+p[1]*rotation[3]+p[2]*rotation[6];
        double y=origin[1]+p[0]*rotation[1]+p[1]*rotation[4]+p[2]*rotation[7];
        double z=origin[2]+p[0]*rotation[2]+p[1]*rotation[5]+p[2]*rotation[8];
        if (z<.0128 || (z<.108 && x*x+y*y>.179*.179)) return 0;
        for (int k=0;k<rails;++k) {
            const double *lo=bounds+6*k,*hi=lo+3;
            if (x>=lo[0] && y>=lo[1] && z>=lo[2] && x<=hi[0] && y<=hi[1] && z<=hi[2]) return 0;
        }
    }
    return 1;
}

extern "C" void scoop_sweep(int count,const double *centres,const double *starts,
                            const double *axes,const double *sides,const double *rim,int nrim,
                            const double *lower,int nlower,const double *rails,int nrails,
                            double padding,uint8_t *ok,double *margin) {
    for (int i=0;i<count;++i) {
        const double *c=centres+2*i,*s=starts+2*i,*a=axes+2*i,*v=sides+2*i;
        double max_r2=0.;
        for (int k=0;k<nrim;++k) {
            const double x=rim[2*k]*v[0]+rim[2*k+1]*a[0],y=rim[2*k]*v[1]+rim[2*k+1]*a[1];
            max_r2=std::max({max_r2,(c[0]+x)*(c[0]+x)+(c[1]+y)*(c[1]+y),
                                    (s[0]+x)*(s[0]+x)+(s[1]+y)*(s[1]+y)});
        }
        margin[i]=.181-padding-std::sqrt(max_r2);ok[i]=margin[i]>.0006;
        if (!ok[i]) continue;
        const double unit[4][2]={{a[0],a[1]},{v[0],v[1]},{1.,0.},{0.,1.}};
        const double mx=.5*(c[0]+s[0]),my=.5*(c[1]+s[1]),hx=.5*(c[0]-s[0]),hy=.5*(c[1]-s[1]);
        unsigned separated=0;
        for (const auto &u:unit) {
            double along=a[0]*u[0]+a[1]*u[1],side=v[0]*u[0]+v[1]*u[1];
            double lo=1e9,hi=-1e9;
            for (int k=0;k<nlower;++k) {
                double w=lower[2*k]*side+lower[2*k+1]*along;lo=std::min(lo,w);hi=std::max(hi,w);
            }
            double extent=(hi-lo)*.5+std::abs(hx*u[0]+hy*u[1])+padding;
            for (int j=0;j<nrails;++j) {
                const double *r=rails+6*j;
                double dx=mx-.5*(r[3]+r[0]),dy=my-.5*(r[4]+r[1]);
                double projected=.5*(std::abs(u[0])*(r[3]-r[0])+std::abs(u[1])*(r[4]-r[1]));
                if (std::abs(dx*u[0]+dy*u[1]+(hi+lo)*.5)>extent+projected) separated|=1u<<j;
            }
        }
        ok[i]=separated==((1u<<nrails)-1);
    }
}
