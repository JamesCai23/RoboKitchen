// Mesh evaluation only. All contacts, forces, enthalpy and transfers are in
// the original solver. Coordinates and each landed spoon deposit are supplied
// from the current exposure, without interpolation between frames.
#include <algorithm>
#include <cstring>
#include <cmath>
using namespace std;
static inline double sq(double x){return x*x;}
static inline double cell(double x,double y,double seed) {
    const double p=x*336+.21*sin(480*y+seed), q=y*336+.19*cos(390*x-seed);
    const double ix=floor(p),iy=floor(q);
    const double n=sin(ix*43.272+iy*19.136+seed)*4312.9,w=n-floor(n);
    const double nx=sin(11*n),ny=sin(67*n);
    const double dx=(p-ix-.5-.14*nx)*(1+.21*ny),dy=(q-iy-.5-.14*ny)*(1-.11*nx);
    const double u=sqrt(dx*dx+dy*dy)/(.072+.208*w*w);
    return double(w>.33)*(pow(max(0.,1.-u*u),.62)-.16*exp(-sq((u-1.)/.21)));
}
template<bool opened>
static void top_grid(int n,const double *__restrict x,const double *__restrict y,
                     const double *__restrict v,const double *__restrict drops,
                     int nd,double *__restrict z, double *__restrict basis, int reuse){
    const double h=v[0], r=v[1],phase=v[2],peak=v[3],phi=v[4],indent=v[5],sag=v[6];
    const double ca=cos(phase),sa=sin(phase);
    const double cx=v[7],cy=v[8],rx=v[9],ry=v[10],c=v[11],s=v[12];
    // For a fixed local grid, store just the terms independent of air,
    // indentation, cream footprint and support compression. Never cache z.
    if(!reuse){
    fill(z,z+n,0.);
    for(int j=0;j<nd;j++){
        const double *a=drops+5*j;
        const double angle=phase+2.13*j,dc=cos(angle),ds=sin(angle),length=.006+.007*a[4];
        const double weight=min(1.,a[2]/42.)*a[3]*(.30+.36*j/max(1,nd-1));
        const double dx=a[0],dy=a[1];
        #pragma omp simd
        for(int i=0;i<n;i++){
            const double xx=x[i]-dx, yy=y[i]-dy, b=xx*dc+yy*ds, t=yy*dc-xx*ds;
            z[i]+=weight*(exp(-sq(b-.004*cos(240*t))/sq(length)-t*t/.00028)-.11);
        }
    }
    #pragma omp simd
    for(int i=0;i<n;i++){
        const double a=x[i],b=y[i],u=sqrt(a*a+b*b)/r,p=a*ca+b*sa,q=b*ca-a*sa;
        const double hill=exp(-sq(p-.011)/.00012-sq(q+.002)/.00020);
        const double flank=exp(-sq(p+.015)/.00008-sq(q-.010)/.00017);
        const double wave=sin(380*sqrt(sq(p+.005)+sq(q-.006))+2.1*sin(88*q+phase));
        const double film=sin(1240*p+cos(586*q))*sin(839*q-421*p);
        const double spot=sq(a-.004)+sq(b+.013);
        basis[i]=.31*peak*(hill+.52*flank-.16)+.50*z[i];
        basis[n+i]=.00156*wave+.00068*film;
        basis[2*n+i]=cell(p,q,phase);
        // Ruptured interior cells are weighted by probe indentation.
        // The cache key includes the transition from zero to nonzero.
        if constexpr(opened){
            basis[3*n+i]=cell(q,p,phase+1.77);
            basis[4*n+i]=exp(-spot/.00010);
            basis[6*n+i]=exp(-spot/.00012);
        }
        basis[5*n+i]=min(1.,max(0.,(1.-u)*6.));
        basis[7*n+i]=.0012*pow(u,16);
    }
    }
    #pragma omp simd
    for(int i=0;i<n;i++){
        const double a=x[i],b=y[i];
        double pits=basis[2*n+i];
        if constexpr(opened){
            const double open=basis[4*n+i]*min(1.,indent/.003);
            pits=pits*(1+.57*open)+.70*open*basis[3*n+i];
        }
        double dz=basis[i]+phi*(basis[n+i]-.00225*pits);
        dz*=basis[5*n+i];
        if constexpr(opened)dz-=indent*basis[6*n+i];
        dz-=sag*max(0.,1.-sq((c*(a-cx)+s*(b-cy))/rx)-sq((c*(b-cy)-s*(a-cx))/ry));
        z[i]=.004+h+min(1.,h/.012)*dz+basis[7*n+i];
    }
}
static void tops(int n,const double *x,const double *y,const double *v,
                 const double *drops,int nd,double *z,double *basis,int reuse){
    if(v[5]==0.)top_grid<false>(n,x,y,v,drops,nd,z,basis,reuse);
    else top_grid<true>(n,x,y,v,drops,nd,z,basis,reuse);
}

extern "C" void cells(int n,const double *__restrict x,const double *__restrict y,
                      double p,double *__restrict out){
    #pragma omp simd
    for(int i=0;i<n;i++)out[i]=cell(x[i],y[i],p);
}

// Particle-in-cell displacement and the wake of both shafts, in bowl coordinates.
// The sampled grid, angular speed, contact and lift come from this exposure.
extern "C" void whites(int n,const double *__restrict x,const double *__restrict y,
                        const double *__restrict v,double *__restrict z){
    const double phi=v[8], speed=v[9],motion=v[10],lift=v[11],stretch=v[12];
    for(int j=0;j<2;j++){
        const double a=v[2*j],b=v[2*j+1],sign=2*j-1.;
        if(speed==0.)break;
        #pragma omp simd
        for(int i=0;i<n;i++){
            const double dx=x[i]-a,dy=y[i]-b,r=sqrt(dx*dx+dy*dy);
            const double wake=sin(301*r+sign*atan2(dy,dx)*2.-motion);
            z[i]+=speed*(.0048*exp(-sq((r-.022)/.010))-.0085*exp(-sq(r/.014))
                         +wake*.0028*exp(-sq(r/.031)));
        }
    }
    for(int j=0;j<2;j++){
        const double a=v[4+2*j],b=v[5+2*j],sign=2*j-1.;
        if(lift*stretch==0.)break;
        #pragma omp simd
        for(int i=0;i<n;i++){
            const double dx=x[i]-a,dy=y[i]-b;
            const double curl=.004*exp(-sqrt(dx*dx+dy*dy)/.010)*(1.-.77*lift/.021);
            const double r=sqrt(sq(dx+curl)+sq(dy+curl*sign));
            z[i]+=lift*stretch*(1.35*exp(-r/.008)+.40*exp(-sq(r/.020)));
        }
    }
    #pragma omp simd
    for(int i=0;i<n;i++){
        const double a=x[i],b=y[i];
        z[i]+=phi*(.0029*sin(197*sqrt(sq(a+.008)+sq(b-.004))+cos(63*b)+sin(62*a)-motion)
                   +.00040*sin(355*a+190*b+cos(280*b)));
    }
}

// Surface tessellation only. The same measured shot parameters determine the
// cream support, the 5-point tangent of each chip and both sides of each glass.
static inline double relief(double p,double q,double turn){
    double lip=max(0.,1.-(p*p+q*q));
    double sweep=.083*sin(9*p+4*q*q+turn)+.037*sin(12*q-4*p*p);
    double tip=.13*exp(-(sq(p-.48)+sq(q+.1))*12.);
    return pow(lip,.67)*(1.+sweep+tip+.095*p+.014*sin(22*q+6*p));
}

extern "C" void skin(int n,int na,const double *x,const double *y,const double *base,
                     const double *unit,double h,float *out){
    for(int k=0;k<n;k++){
        out[3*k]=x[k];out[3*k+1]=y[k];out[3*k+2]=base[k]+h*unit[k];
        if(k<n-na){
            int b=2*n-2*na-(k/na)*na+k%na;
            out[3*b]=x[k];out[3*b+1]=y[k];out[3*b+2]=base[k];
        }
    }
}

extern "C" void curls(int n,int landed,const double *v,const double *x,const double *y,
                      double *z,const double *dx,const double *dy,const double *offset,
                      const double *height,float *out,double *cap_z,int reuse_relief){
    const double cx=v[0],cy=v[1],rx=v[2],ry=v[3],c=v[4],s=v[5],turn=v[6],h=v[7];
    if(h>0. && !reuse_relief)for(int a=0;a<5;a++){
        #pragma omp simd
        for(int i=0;i<landed;i++){
            int k=a*n+i;
            double u=x[k]-cx,w=y[k]-cy;
            cap_z[k]=h*relief((c*u+s*w)/rx,(c*w-s*u)/ry,turn);
        }
    }
    if(h>0.)for(int a=0;a<5;a++)
        for(int i=0;i<landed;i++)z[a*n+i]+=cap_z[a*n+i];
    for(int i=0;i<n;i++){
        double gx=clamp((z[n+i]-z[2*n+i])/.0025,-1.20,1.20);
        double gy=clamp((z[3*n+i]-z[4*n+i])/.0025,-1.20,1.20);
        for(int j=24*i;j<24*i+24;j++){
            double b=i<landed ? z[i]+gx*dx[j]+gy*dy[j]-.00009 : height[i-landed];
            out[3*j+2]=b+offset[j];
        }
    }
}

extern "C" void glass(int n,int na,int rows,const double *x,const double *y,const double *z,
                      const double *cs,const double *sn,const double *height,const double *radius,
                      const double *coeff,double phi,float *out){
    for(int k=0;k<n;k++){
        out[3*k]=x[k];out[3*k+1]=y[k];out[3*k+2]=max(.0015,z[k]);
    }
    for(int j=0;j<rows;j++)for(int i=0;i<na;i++){
        double r=radius[j]-phi*coeff[j*na+i];
        int k=n+j*na+i;
        out[3*k]=r*cs[i];out[3*k+1]=r*sn[i];out[3*k+2]=height[j];
    }
}

// Both polar fields live on the same equal-area grid. Share only the four
// sampling addresses and weights, never the two fields or their results.
extern "C" void mix(int n,const double *x,const double *y,const double *v,
                    const double *noise,const double *pores,int nr,int na,
                    const double *film,const double *cover,double *out,int reuse){
    const double a=v[0],b=v[1],roll=v[2],cx=v[3],cy=v[4],air=v[5],th=v[6],r=v[7];
    const double scale=na/(2*M_PI);
    auto wake=out;auto wave=out+n;auto grit=out+2*n;auto mound=out+3*n;auto tint=out+4*n;
    // Air, shear and ripple keep changing during a carry. Cache only the
    // coordinate terms and the two separately advected film fields.
    auto bank=out+5*n;auto folds=out+6*n;auto bubbles=out+7*n;
    if(!reuse){
    #pragma omp simd
    for(int i=0;i<n;i++){
        double X=x[i],Y=y[i],dx=X-cx,dy=Y-cy;
        double p=dx*a+dy*b,q=dy*a-dx*b;
        double t=p-.006*sin(105*q)+.004*sin(58*p-67*q);
        double ridge=.014*exp(-sq((t-.012)/.011)-sq(q/.032));
        double channel=-.009*exp(-sq((t+.007)/.008)-sq(q/.030));
        double swirl=sqrt(sq(X+.008*sin(54*Y))+sq(Y-.008*cos(61*X)));
        double crest=.5+.5*sin(267*swirl-2*atan2(Y,X)+sin(90*X+34*Y));
        double seams=.0012*sin(413*X+129*Y+2*sin(178*Y))+.00071*cos(763*Y-448*X);
        bank[i]=ridge+channel;
        folds[i]=.008*crest*crest*crest+seams;
        bubbles[i]=noise[i]*.00025-pores[i]*.00123;
        wave[i]=cos(144*X+2.*sin(81*Y+th)+.6*sin(90*X-42*Y));
        grit[i]=sin(682*X+cos(319*Y))*sin(743*Y+cos(314*X));
    }
    for(int i=0;i<n;i++){
        double ri=clamp((x[i]*x[i]+y[i]*y[i])/(r*r)*nr-.5,0.,nr-1.00001);
        double aj=atan2(y[i],x[i])*scale-.5;
        int j=int(floor(aj)),base=int(ri)*na,l=base+(j+na)%na,h=base+(j+1+na)%na;
        double u=ri-int(ri),w=aj-j;
        auto sample=[&](const double *field){
            return ((1-w)*field[l]+w*field[h])*(1-u)+((1-w)*field[l+na]+w*field[h+na])*u;
        };
        mound[i]=.038*tanh(sample(film)/.045);
        tint[i]=sample(cover);
    }
    }
    #pragma omp simd
    for(int i=0;i<n;i++)wake[i]=bank[i]*roll+air*folds[i]+air*bubbles[i];
}

// Compare final USD precision, avoiding temporary per-coordinate masks.
extern "C" int equal_grid(size_t bytes,const void *a,const void *b){
    return std::memcmp(a,b,bytes)==0;
}

// All grids for one glass use the same measured height and footprint. Work on
// disjoint point arrays with the GIL released. No USD or solver calls here.
extern "C" void vessel(int n,int na,int rows,int nd,const double *v,const double *drops,
                       const double *u,const double *cs,const double *sn,
                       const double *wall,double *scratch,int reuse,float *out,
                       const double *grid,float *cream,int cream_reuse,
                       int chips,int landed,const double *probes,const double *shape,
                       const double *flying,float *strips,int chip_reuse,double *chip_grid,int reuse_relief){
    // scratch: 11*n doubles for top, rows*na for walls, 11*37*104 for cap.
    auto x=scratch,y=x+n,z=y+n,basis=z+n,coeff=basis+8*n;
    if(!reuse){
        for(int i=0;i<n;i++){x[i]=v[1]*u[i]*cs[i];y[i]=v[1]*u[i]*sn[i];}
        for(int j=0;j<rows;j++){
            double h=wall[j];
            #pragma omp simd
            for(int k=0;k<na;k++){
                double a=wall[2*rows+k];
                coeff[j*na+k]=cell(a*v[1],h,v[13])*.0017+
                        .00029*(1.+sin(111*a+391*h+cos(523*h)));
            }
        }
    }
    tops(n,x,y,v,drops,nd,z,basis,reuse);
    glass(n,na,rows,x,y,z,cs,sn,wall,wall+rows,coeff,v[4],out);
    // v[14:22] is the current cream transform, turn and relief.
    auto cap=v+14;
    if(cap[7]>0){
        constexpr int m=37*104;
        auto a=coeff+na*rows,b=a+m,c=b+m;
        if(!cream_reuse)for(int k=0;k<m;k++){
            double p=grid[k]*cap[2],q=grid[k+m]*cap[3];
            a[k]=cap[0]+p*cap[4]-q*cap[5];
            b[k]=cap[1]+q*cap[4]+p*cap[5];
        }
        tops(m,a,b,v,drops,nd,c,c+m,cream_reuse);
        skin(m,104,a,b,c,grid+2*m,cap[7],cream);
    }
    if(chips){
        const int m=5*chips;
        tops(m,probes,probes+m,v,drops,nd,chip_grid,chip_grid+m,chip_reuse);
        curls(chips,landed,cap,probes,probes+m,chip_grid,shape,shape+24*chips,
              shape+48*chips,flying,strips,chip_grid+9*m,reuse_relief);
    }
}

// Six cross-sections, four corners and two end faces per real shaving.
// Preserve the seeded variation and the existing face order.
extern "C" void strip_layout(int n,const double *data,const double *rnd,const double *t,
                             float *points,int *faces,double *probes,double *shape){
    for(int i=0;i<n;++i){
        auto r=rnd+5*i;
        double x=data[3*i],y=data[3*i+1],mass=data[3*i+2];
        double angle=r[0]*M_PI,cs=cos(angle),sn=sin(angle),scale=pow(mass/.00103,.3333);
        double len=.00238*(1.+.30*r[1])*scale,w=.00070*(1.+.24*r[2])*scale;
        double thick=mass*1.e-6/1.28/(len*w);
        for(int k=0;k<5;++k){
            probes[k*n+i]=x+(k==1?.00125:k==2?-.00125:0.);
            probes[(k+5)*n+i]=y+(k==3?.00125:k==4?-.00125:0.);
        }
        for(int k=0;k<6;++k){
            double u=t[k],curve=r[3]*len*u*u,width=.5*w*(1.+.22*sin(10*u+angle));
            for(int l=0;l<4;++l){
                int j=24*i+4*k+l;
                double bend=curve+((l==1||l==2)?width:-width);
                double a=x+len*u*cs-sn*bend,b=y+len*u*sn+cs*bend;
                points[3*j]=a;points[3*j+1]=b;
                shape[j]=a-x;shape[24*n+j]=b-y;
                shape[48*n+j]=sq(u+.15*r[4])*len*.39+(l>=2?thick:0.);
                if(k==5)continue;
                int *quad=faces+4*(i*20+4*k+l);
                quad[0]=j;quad[1]=j+(l==3?-3:1);
                quad[2]=quad[1]+4;quad[3]=j+4;
            }
        }
        for(int k=0;k<4;k++){
            faces[4*(20*n+i)+k]=24*i+3-k;
            faces[4*(21*n+i)+k]=24*i+20+k;
        }
    }
}
