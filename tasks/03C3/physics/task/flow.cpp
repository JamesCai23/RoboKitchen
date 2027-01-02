// Physical gradients of the two support layers and the three circular rims.
// Use the same finite differences, yield thresholds and substep order as Food.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
constexpr int N=65;
constexpr double dx=.005;
using Index=int64_t;
static int cell(double x){return clamp(int(nearbyint(x/dx))+N/2,0,N-1);}
static double norm(double x,double y){return sqrt(x*x+y*y);}
// One gather from the actual pan and dish grids. No changes to the order
// of the mass convolutions or to the per-layer pressure gradients.
extern "C" void gather(int n,double radius,const double* p,const double* plates,
                       const double* a0,const double* w0,const double* a1,const double* w1,
                       const double* a2,const double* w2,Index* vessel,double* floor,
                       double* base,double* white){
    const double* a[]={a0,a1,a2};
    const double* w[]={w0,w1,w2};
    for(int i=0;i<n;i++,p+=3){
        const double x=p[0],y=p[1];
        int j=norm(x,y)<radius?0:3;
        double dx=x,dy=y;
        floor[i]=j==0?.001:-.006;
        for(int k=0;k<2;k++){
            double u=x-plates[2*k],v=y-plates[2*k+1],r=norm(u,v);
            if(r<.123){
                // Caller applies the same ceramic profile to these radii.
                j=k+1;dx=u;dy=v;floor[i]=r;
            }
        }
        vessel[i]=j;
        if(j==3 || !a[j]){base[i]=white[i]=0.;continue;}
        int k=cell(dx)*N+cell(dy);
        base[i]=a[j][k];white[i]=w[j][k];
    }
}

// Neighbour impulses in original parcel order, including the reaction of
// the live domes and the outer dish lip. Each leaf keeps its own mass.
extern "C" void leaf_push(int n,int m,const double* xy,const Index* sup,const double* widths,
                          const double* centers,const Index* rests,const double* radii,
                          const double* plates,double* dv){
    for(int i=0;i<n;i++){
        double x=xy[2*i],y=xy[2*i+1],vx=0,vy=0;
        for(int j=0;j<n;j++)if(sup[j]==sup[i]){
            double a=x-xy[2*j],b=y-xy[2*j+1],d=max(1.e-8,norm(a,b));
            double force=max(0.,widths[i]+widths[j]-d)/d;
            vx+=a*force;vy+=b*force;
        }
        vx*=4.2;vy*=4.2;
        for(int j=0;j<m;j++)if(rests[j]==sup[i]){
            double a=x-centers[2*j],b=y-centers[2*j+1],d=max(1.e-8,norm(a,b));
            double force=7.5*max(0.,radii[j]+widths[i]*1.1-d)/d;
            vx+=a*force;vy+=b*force;
        }
        if(sup[i]>0){
            int k=min(1,int(sup[i]-1));
            x-=plates[2*k];y-=plates[2*k+1];
        }
        double d=max(1.e-8,norm(x,y));
        double resist=6*max(0.,d-(sup[i]==0?.111:.091))/d;
        vx-=x*resist;vy-=y*resist;
        double scale=min(1.,.097/max(1.e-9,norm(vx,vy)));
        dv[2*i]=vx*scale;dv[2*i+1]=vy*scale;
    }
}
extern "C" void pressure(int n,double h,const double *p,double *v,
                         const Index *support,const bool *base,const bool *white,
                         const bool *ground,const double *soft,const double *phase,
                         const double *plates,int j,const double *a,const double *w){
    // Gel relaxation uses the carrier at the same support.
    bool any=false;
    for(int i=0;i<n;i++)if(ground[i] && support[i]==j && base[i]){any=true;break;}
    if(!any)return;
    for(int i=0;i<n;i++){
        if(!ground[i]||support[i]!=j||!(base[i]||white[i]))continue;
        double x=p[3*i]-(j?plates[2*j-2]:0), y=p[3*i+1]-(j?plates[2*j-1]:0);
        int r=cell(x),c=cell(y);
        int l=max(0,r-1),u=min(N-1,r+1),b=max(0,c-1),t=min(N-1,c+1);
        auto value=[&](int k){return base[i]? a[k]+w[k]*.20 : w[k];};
        double gx=(value(u*N+c)-value(l*N+c))/((u-l)*dx);
        double gy=(value(r*N+t)-value(r*N+b))/((t-b)*dx);
        if(base[i]){
            double d=norm(x,y),slope=clamp((d-(j?.079:.105))/.013,0.,2.);
            gx+=x/max(1.e-6,d)*slope;gy+=y/max(1.e-6,d)*slope;
            double stress=max(0.,1-(.018+.25*soft[i])/max(1.e-6,norm(gx,gy)));
            v[3*i]-=h*3.4*clamp(gx*stress,-1.1,1.1);
            v[3*i+1]-=h*3.4*clamp(gy*stress,-1.1,1.1);
        }else{
            double excess=max(0.,1-(.32+.13*phase[i])/max(1.e-6,norm(gx,gy)));
            v[3*i]-=h*4.8*gx*excess;
            v[3*i+1]-=h*4.8*gy*excess;
        }
    }
}
extern "C" void flight(int n,double h,double *p,double *v,const bool *free_body,
                       const double *thick,const double *plates){
    for(int i=0;i<n;i++,p+=3,v+=3){
        if(!free_body[i])continue;
        double px=p[0],py=p[1];
        v[2]-=9.81*h;
        for(int a=0;a<3;a++)p[a]+=v[a]*h;
        for(int j=0;j<3;j++){
            double inner=j?.117:.127,lip=j?.017:.059,rim=j?.122:.145;
            if(p[2]>=lip+thick[i])continue;
            double cx=j?plates[2*j-2]:0,cy=j?plates[2*j-1]:0;
            double x=p[0]-cx,y=p[1]-cy,d=norm(x,y);
            double maxr=inner+(rim-inner)*clamp((p[2]-.006)/lip,0.,1.)-min(.012,thick[i]);
            if(d<=maxr||norm(px-cx,py-cy)>=rim)continue;
            x/=d;y/=d;
            p[0]=cx+x*maxr;p[1]=cy+y*maxr;
            double outward=max(0.,v[0]*x+v[1]*y);
            v[0]-=x*outward;v[1]-=y*outward;
        }
    }
}

// Top of each supported tomato and yolk above a leaf centre. The radii
// and sag are still computed from the current mass and flare by Food.
extern "C" void leaf_caps(int n,int m,const Index* leaves,const Index* caps,
                          const Index* vessel,const Index* support,const double* p,
                          const double* radii,const double* bottom,double* level){
    for(int a=0;a<n;a++){
        const Index i=leaves[a],j=vessel[i];
        if(j<0 || j>2)continue;
        for(int b=0;b<m;b++){
            const Index k=caps[b];
            if(support[k]!=j)continue;
            const double x=(p[3*i]-p[3*k])/radii[3*b];
            const double y=(p[3*i+1]-p[3*k+1])/radii[3*b+1];
            const double r=x*x+y*y;
            if(r<1.)level[i]=max(level[i],bottom[b]+radii[3*b+2]*sqrt(max(0.,1.-r)));
        }
    }
}
