// All distances in m. Rebuild the clipped projection at each 240 Hz contact.
// Only the index map of the convex proxy can be reused between solves.
#include <algorithm>
#include <cmath>
#include <vector>
using std::max;
using std::min;
struct V { double x,y,z; };
struct P { double x,y; };
static double orient(P a,P b,P c) {
    return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
extern "C" int contact_span(int n,const V *local,int ne,const int *edges,const double *r,
                            const V *delta,const V *axis,double radius,double *out) {
    thread_local std::vector<V> rotated;
    thread_local std::vector<P> pts,hull;
    rotated.resize(n);
    pts.clear();
    for(int i=0;i<n;++i) {
        auto v=local[i];
        auto row=[&](int j){return r[j]*v.x+r[j+1]*v.y+r[j+2]*v.z;};
        V p={row(0),row(3),row(6)};
        rotated[i]=p;
        if(p.z>=delta->z)pts.push_back({p.x,p.y});
    }
    if(pts.empty())return 0;
    if(int(pts.size())<n)for(int i=0;i<ne;++i){
        auto a=rotated[edges[2*i]],b=rotated[edges[2*i+1]];
        if((a.z>=delta->z)==(b.z>=delta->z))continue;
        double t=(delta->z-a.z)/(b.z-a.z);
        pts.push_back({a.x+t*(b.x-a.x),a.y+t*(b.y-a.y)});
    }
    std::sort(pts.begin(),pts.end(),[](P a,P b){return a.x<b.x || (a.x==b.x && a.y<b.y);});
    hull.resize(2*pts.size()+1);
    int k=0;
    auto add=[&](P v,int base){
        while(k>=base+2 && orient(hull[k-2],hull[k-1],v)<=0.)--k;
        hull[k++]=v;
    };
    for(auto v:pts)add(v,0);
    int base=k-1;
    for(int i=int(pts.size())-2;i>=0;--i)add(pts[i],base);
    if(--k<3)return -1;
    double lo=INFINITY,hi=-INFINITY;
    // Minkowski offset of every edge, including round ends.
    for(int i=0;i<k;++i){
        double x=hull[i].x-delta->x,y=hull[i].y-delta->y;
        double ex=hull[i+1].x-hull[i].x,ey=hull[i+1].y-hull[i].y;
        double a=axis->x*x+axis->y*y,b=-axis->y*x+axis->x*y;
        double h=radius*radius-b*b;
        if(h>=0.){double d=std::sqrt(h);lo=min(lo,a-d);hi=max(hi,a+d);}
        double u=axis->x*ex+axis->y*ey,v=-axis->y*ex+axis->x*ey;
        if(std::abs(v)>1.e-12){
            double scale=radius/max(1.e-14,std::sqrt(ex*ex+ey*ey));
            double t=(u*scale-b)/v;
            if(t>=0. && t<=1.){double x0=a+v*scale+t*u;lo=min(lo,x0);hi=max(hi,x0);}
        }
    }
    out[0]=lo;out[1]=hi;
    return 1;
}

// Initial force and angular feedback for the ten tools. The individual
// knife and jaw reactions and final saturation still follow in World.step.
static void limit(double *v,double c){
    double d=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    if(d>c)for(int j=0;j<3;++j)v[j]*=c/d;
}
static void unit(const double *src,double *q) {
    double d=std::sqrt(src[0]*src[0]+src[1]*src[1]+src[2]*src[2]+src[3]*src[3]);
    for(int j=0;j<4;++j)q[j]=src[j]/d;
}
extern "C" void feedback(int n,int sticks,int basket,int wire,int loaded,
                         const double *pose,const double *vel,const double *goal,
                         const double *qgoal,const double *mass,const double *contents,
                         const double *inertia,double *force,double *torque,double *reaction,double *drive){
    for(int i=0;i<n;++i,pose+=7,vel+=6,goal+=3,qgoal+=4,inertia+=9,force+=3,torque+=3,reaction+=3) {
        double d[3],a[3];
        for(int j=0;j<3;++j){d[j]=goal[j]-pose[j];a[j]=480*d[j]-42*vel[j];}
        limit(a,48.);
        for(int j=0;j<3;++j){
            double acc=a[j]+(j==2?9.81:0.);
            force[j]=mass[i]*acc;
            reaction[j]=-contents[i]*acc;
        }
        if(i==sticks){
            double dist=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
            for(int j=0;j<3;++j)drive[j]=47*d[j];
            limit(drive,min(loaded?1.65:1.9,std::sqrt(24*dist)));
            for(int j=0;j<3;++j)drive[j]=85*(drive[j]-vel[j]);
            limit(drive,loaded?16.:22.);
            for(int j=0;j<3;++j)force[j]=mass[i]*(drive[j]+(j==2?9.81:0.));
        }
        if(i==basket || i==wire){
            for(int j=0;j<3;++j)a[j]=650*d[j]-39*vel[j];
            limit(a,14.);
            for(int j=0;j<3;++j)force[j]+=a[j];
        }
        // q_goal * inverse(q), shortest rotation. The inertia tensor is local.
        double q[4],g[4],e[4],alpha[3];
        unit(pose+3,q);unit(qgoal,g);
        for(int j=0;j<3;++j){
            int u=(j+1)%3,v=(j+2)%3;
            e[j]=q[3]*g[j]-g[3]*q[j]-(g[u]*q[v]-g[v]*q[u]);
        }
        e[3]=g[3]*q[3]+g[0]*q[0]+g[1]*q[1]+g[2]*q[2];
        double len=std::sqrt(e[0]*e[0]+e[1]*e[1]+e[2]*e[2]);
        double angle=2*std::atan2(len,std::abs(e[3]));
        bool neg=e[3]<0 || (e[3]==0 && (e[0]<0 || (e[0]==0 && (e[1]<0 || (e[1]==0 && e[2]<0)))));
        double scale=(neg?-1.:1.)*(len>0.?angle/len:2.);
        for(int j=0;j<3;++j)alpha[j]=300*(scale*e[j])-31*vel[j+3];
        limit(alpha,75.);
        double x=q[0],y=q[1],z=q[2],w=q[3];
        const double rot[9]={x*x-y*y-z*z+w*w,2*(x*y-w*z),2*(x*z+w*y),
          2*(x*y+w*z),-x*x+y*y-z*z+w*w,2*(y*z-w*x),
          2*(x*z-w*y),2*(y*z+w*x),-x*x-y*y+z*z+w*w};
        double local[3],t[3];
        for(int j=0;j<3;++j)local[j]=rot[j]*alpha[0]+rot[3+j]*alpha[1]+rot[6+j]*alpha[2];
        for(int j=0;j<3;++j)t[j]=inertia[3*j]*local[0]+inertia[3*j+1]*local[1]+inertia[3*j+2]*local[2];
        for(int j=0;j<3;++j)torque[j]=rot[3*j]*t[0]+rot[3*j+1]*t[1]+rot[3*j+2]*t[2];
    }
}

// After the current blade / grip / push reaction. Match the former float64
// limiter and the float32 PhysX application. Work is evaluated before narrowing.
extern "C" double resolve_tools(int n, const double *force,const double *torque,
        const double *reaction,const double *velocity,double *actuator_sum,
        double *reaction_sum,float *f,float *t) {
    double power=0.;
    for(int i=0;i<n;++i,velocity+=6) {
        double drive[3],twist[3];
        for(int j=0;j<3;++j){
            int k=3*i+j;
            drive[j]=force[k]-reaction[k];
            twist[j]=torque[k];
        }
        limit(drive,42.);
        limit(twist,.7);
        for(int j=0;j<3;++j) {
            int k=3*i+j;
            double applied=drive[j]+reaction[k];
            actuator_sum[k]+=drive[j]/12.;
            reaction_sum[k]+=reaction[k]/12.;
            power+=applied*velocity[j]+twist[j]*velocity[j+3];
            f[k]=float(applied);
            t[k]=float(twist[j]);
        }
    }
    return power;
}
