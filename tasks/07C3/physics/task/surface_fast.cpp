// Per-layer material frame and cross section. The 36 x 10 mesh, optical
// response and wall constraints are identical to the NumPy definition.
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
using namespace std;
namespace {
struct D { double x,y,z; };
struct F3 { float x,y,z; };
D operator+(D a,D b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
D operator-(D a,D b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
D operator*(D a,double k) {return {a.x*k,a.y*k,a.z*k};}
D cross(D a,D b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
D unit(D a){return a*(1/max(1.e-9,sqrt(a.x*a.x+a.y*a.y+a.z*a.z)));}
D tint(D a,D b,double t){return a+(b-a)*t;}
F3 output(D a){return {float(a.x),float(a.y),float(a.z)};}
inline double sq(double a){return a*a;}
inline double normxy(D a){return sqrt(sq(a.x)+sq(a.y));}
inline double clip1(double a){return clamp(a,0.,1.);}
}
struct Fibre { D pos,tint;double wet; };
extern "C" void ribbons_native(int n,int mode,int update,Fibre* local,const double* cfg,const D* centres,
    const double* params,const double* meta, F3* points, F3* colors, float* temp) {
    // mode: 0 falling, 1 in pan or bowls, 2 raw vessel, 3 ladle
    const double u[]={1,.93,.56,-.18,-.87,-1,-.93,-.25,.53,.93};
    const double face[]={0,.86,1,1,.9,.08,-.83,-1,-1,-.86};
    const D origin={cfg[1],cfg[2],cfg[3]};
    const double scale=cfg[0],radius=cfg[4],height=cfg[5],level=cfg[6],wet=cfg[7];
    const double angle=cfg[8],span=cfg[9],slide=clip1((angle-.48)/1.46);
    const double cs=cos(angle),sn=sin(angle);
    if(update){
    auto shape=[&](int lo,int hi){
        for(int k=lo;k<hi;k++){
            const double *info=meta+10*k,*p=params+6*k;
            const double a=p[0]+info[4]*5,b=p[1],gold=p[2],phase=6.28*info[9];
            const double l=scale*(.020+.016*info[6])*(1-.19*gold);
            const double fold=(.35+.65*info[4])*b;
            const D base=tint({.913,.875,.637},{.817,.581,.189},b);
            D line[36];
            double turns[36],seams[36],arcs[36];
            for(int j=0;j<36;j++){
                const double q=j*(2./35)-1,t=(1.02+1.18*info[5])*(q+.074*sin(3*q+phase));
                const double curl=sq(q*q)*b;
                double x=l*sin(t)+.004*curl*cos(6*q+phase);
                double y=l*(cos(t)-.52)+b*(.0049*sin(4*q+phase)+.003*curl*cos(8*q+a));
                double z=(.0024+.004*info[7])*(1-.67*b)*sin(t*1.62+a);
                z+=.0011*b*cos(7*q+phase)+.0019*curl*sin(6*q+a);
                const double seam=phase+q*(7.5+8*info[6])+1.1*sin(4*q+a);
                x+=fold*(.0023*sin(seam*.81)+.0010*cos(2*seam+phase));
                y+=fold*(.0031*cos(seam)+.0011*sin(2*seam+phase));
                z+=fold*(.0016*sin(seam+a)+.00043*cos(2*seam));
                line[j]={x*cos(a)-y*sin(a),x*sin(a)+y*cos(a),z};
                turns[j]=(1-.37*b)*sin(a+t)+.48*b*sin(4*q+phase)+.97*curl*cos(7*q+a)
                         +fold*(.78*sin(seam)+.37*cos(2*seam+a));
                arcs[j]=t;
                seams[j]=seam;
            }
            for(int j=0;j<36;j++){
                const double q=j*(2./35)-1,turn=turns[j],seam=seams[j],t=arcs[j];
                D d=unit(line[min(j+1,35)]-line[max(j-1,0)]);
                D side=unit(cross({0,0,1},d)),upper=unit(cross(d,side))*cos(turn)+side*sin(turn);
                D across=unit(cross(upper,d));
                double taper=(1-(.55+.32*info[7])*sq(q*q)*abs(q))*(1+.105*sin(5*q+phase));
                double w=(.0023+.0024*info[8])*(1-.54*gold)*taper;
                w*=1-b*(.17+.27*info[5]+.12*sin(seam)+.064*cos(2.4*seam));
                const double thick=(.00084+.00044*info[5])*(1-.42*b-.30*gold)*sqrt(taper);
                const double arch=(.19+.09*sin(4*q+phase))*w;
                double brown=clip1(gold*(1.34+.21*sin(3*t+phase))+.12*gold*sq(q*q));
                double streak=b*(.14*sin(.77*seam)+.075*cos(1.72*seam)+.30*(info[1]-.5));
                D col=tint(base,{.119,.021,.0025},clip1(brown+streak*gold*1.65));
                col=col*(1+b*(.075*sin(2.45*seam)+.05*cos(3.75*seam)));
                for(int h=0;h<10;h++){
                    const int ij=360*k+10*j+h;
                    double U=u[h],H=thick*face[h]+arch*U*U;
                    D v=line[j]+across*(w*U)+upper*H;
                    double fibres=1+.068*sin(12*U+phase+q)+.13*sq(U*U*U);
                    D shade=col*fibres*(.89+.21*info[9]);
                    local[ij]={v,shade,1+.085*sin(7*U+phase+seam)};
                }
            }
        }
    };
    int nt=min(4,(n+79)/80);
    vector<thread> wd;
    for(int i=1;i<nt;++i)wd.emplace_back(shape,n*i/nt,n*(i+1)/nt);
    shape(0,n/nt);
    for(auto& th:wd)th.join();
    }
    auto work=[&](int lo,int hi){
        for(int k=lo;k<hi;++k){
            const double* p=params+6*k;
            for(int j=0;j<36;++j) {
                for(int h=0;h<10;++h) {
                    int ij=360*k+10*j+h;
                    double U=u[h];
                    D v=local[ij].pos+centres[k];
                    D shade=local[ij].tint;
                    if(mode==1){
                        v.z=max(height+.0001,v.z);
                        D delta=v-origin;
                        double r=radius-.002-.009*max(0.,1-(v.z-height)/.008);
                        double a=min(1.,r/max(1.e-6,normxy(delta)));
                        v.x=origin.x+a*delta.x;v.y=origin.y+a*delta.y;
                        double edge=wet*clip1((v.z-level)/.0024);
                        shade=tint(shade,{.148,.031,.0035},wet*(.56-.52*edge));
                        shade=shade*local[ij].wet;
                    }else if(mode>=2){
                        v.x=v.x*(1-slide)+radius*.96*slide;
                        v.z=v.z*(1-slide)+height*.95*slide;
                        double a=min(1.,(radius-.002)/max(1.e-5,normxy(v)));
                        v.x*=a;v.y*=a;v.z=clamp(v.z,.0033,height);
                        if(mode==3){
                            v.x=v.x*span+(1-span)*(.90*radius);
                            v.y*=sqrt(span);
                            if(isfinite(level))v.z=min(v.z,((level-origin.z)+v.x*sn)/max(.01,cs)+.0014);
                            const double *z=cfg+10,*r=cfg+18;
                            v.z=clamp(v.z,z[0]+.0003,height-.00025);
                            int k=1;
                            while(k<7&&z[k]<v.z)k++;
                            double wall=r[k-1]+(v.z-z[k-1])*(r[k]-r[k-1])/(z[k]-z[k-1])-.00036;
                            a=min(1.,wall/max(1.e-6,normxy(v)));
                            v.x*=a;v.y*=a;
                        }
                        v=D{cs*v.x+sn*v.z,v.y,-sn*v.x+cs*v.z}+origin;
                    }
                    points[ij]=output(v);colors[ij]=output(shade);
                    temp[ij]=float(p[3]+(p[4]-p[3])*.19*(1-abs(U)));
                }
            }
        }
    };
    int threads=min(4,(n+155)/156);
    vector<thread> pool;
    for(int i=1;i<threads;i++)pool.emplace_back(work,n*i/threads,n*(i+1)/threads);
    work(0,n/threads);
    for(auto& t:pool)t.join();
}
extern "C" void extent_native(int n,const F3 *v, F3* bounds) {
    F3 lo=v[0],hi=v[0];
    for(int i=1;i<n;i++){
        lo={min(lo.x,v[i].x),min(lo.y,v[i].y),min(lo.z,v[i].z)};
        hi={max(hi.x,v[i].x),max(hi.y,v[i].y),max(hi.z,v[i].z)};
    }
    bounds[0]=lo;bounds[1]=hi;
}
// Accumulate in the same corner-major order as numpy.add.at.
extern "C" void normals_native(int n,int m,const F3 *v,const int* f,F3 *out){
    vector<F3> face(m);
    for(int i=0;i<m;i++) {
        F3 a=v[f[3*i]],b=v[f[3*i+1]],c=v[f[3*i+2]];
        float x=b.x-a.x,y=b.y-a.y,z=b.z-a.z,X=c.x-a.x,Y=c.y-a.y,Z=c.z-a.z;
        face[i]={y*Z-z*Y,z*X-x*Z,x*Y-y*X};
    }
    for(int corner=0;corner<3;corner++)for(int i=0;i<m;i++){
        F3 &g=out[f[3*i+corner]];
        g.x+=face[i].x;g.y+=face[i].y;g.z+=face[i].z;
    }
    for(int i=0;i<n;i++){
        F3 a=out[i];
        float l=max(1.e-16f,sqrt(a.x*a.x+a.y*a.y+a.z*a.z));
        out[i]={a.x/l,a.y/l,a.z/l};
    }
}

// Evaluate the existing 65 x 200 curd field in contiguous storage.
// Values come from the live melt solver. The deposition map stays in bread coordinates.
extern "C" void curd_native(int nr,int na,int nx,int ny, const double* r,const double* weights,
 const double *density,const double *fold,const double *grain,const double *pool,
 const double *dome,const double *lip,const double *vent,
 const double *melt12,const double *dose12,const double *temp12,
 const double *x,const double *y,const double *crust,const int *lo,const double *fraction,
 const double *params, D *xyz, D *rgb, double *hot, double *gloss) {
    const int n=nr*na;
    vector<double> melt(n), exposure(n), h(n), foam(n);
    vector<double> X(na), Y(na), span(na);
    for(int i=0;i<n;++i) {
        double m=0,d=0,T=0;
        for(int b=0;b<12;++b) {
            double w=weights[i*12+b];m+=w*melt12[b];d+=w*dose12[b];T+=w*temp12[b];
        }
        melt[i]=m;exposure[i]=.72*d+.28*params[0];hot[i]=T;
    }
    for(int j=0;j<na;++j) {
        int i=(nr-1)*na+j, u=lo[j],v=(u+1)%nx;
        double f=fraction[j];
        span[j]=clamp(.59+.316*melt[i]+.027*fold[i]+.042*pool[i]+.03*(density[i]-1),.54,.995);
        X[j]=(1-f)*x[u]+f*x[v];Y[j]=(1-f)*y[u]+f*y[v];
    }
    for(int row=0;row<nr;++row){
        double rr=r[row], r2=rr*rr,r7=r2*r2*r2*rr;
        for(int j=0;j<na;++j) {
            int i=row*na+j, u=lo[j],v=(u+1)%nx;
            double f=fraction[j],rad=rr*span[j];
            double p=rad*(ny-1);
            int a=int(p);double g=p-a;
            double b=(1-f)*((1-g)*crust[a*nx+u]+g*crust[(a+1)*nx+u])
                          +f*((1-g)*crust[a*nx+v]+g*crust[(a+1)*nx+v]);
            b+=(.15+.85*r7-1)*(b-params[1]);
            xyz[i]={rad*X[j],rad*Y[j],b};
            double gas=melt[i]*clip1((hot[i]-83)/43+exposure[i]);
            double dry=clip1(3*exposure[i]+.32*gas);
            h[i]=(1-r7)*clamp(.88+.12*density[i]+.055*fold[i]+.034*pool[i],.60,1.38)*melt[i];
            foam[i]=gas*(dome[i]+.00049*lip[i]-.00127*vent[i]+.00013*grain[i])*(1-r7*r2);
            double edge=clip1((rr-.64+.05*pool[i]+.054*fold[i]+.017*grain[i])*3.1);
            double skin=.25*lip[i]+.46*vent[i]+128*dome[i];
            double act=max(0.,.41+.24*fold[i]+.10*grain[i]+.22*pool[i]+.94*skin+1.26*edge);
            double toast=1-exp(-3.05*exposure[i]*act);
            D clr=tint({1.,.862,.51},{.965,.465,.064},clip1((toast-.09)*2.14));
            rgb[i]=tint(clr,{.44,.102,.011},clip1((toast-.45)*2.38))
                   *clamp(1+.037*grain[i]+.045*fold[i]-.13*vent[i],.58,1.14);
            gloss[i]=clamp(.128+.036*fold[i]-.022*pool[i]+.042*grain[i]+.24*toast+.075*(1-dry),.085,.49);
        }
    }
    double volume=0.;
    for(int row=0;row<nr;++row)for(int j=0;j<na;++j) {
        int i=row*na+j;
        D da=(xyz[j==na-1?i:i+1]-xyz[j?i-1:i])*((j==0||j==na-1)?1.:.5);
        D dr=(xyz[row==nr-1?i:i+na]-xyz[row?i-na:i])*((row==0||row==nr-1)?1.:.5);
        volume+=h[i]*abs(da.x*dr.y-dr.x*da.y);
    }
    double dz=params[2]/max(1.e-12,volume);
    for(int i=0;i<n;++i)xyz[i].z+=max(.00008,h[i]*dz+foam[i]);
}

// Same squared planar distance and first-minimum tie rule as NumPy argmin.
extern "C" int nearest_native(int n,const D* v,double x,double y) {
    int best=0;
    double minD=sq(v[0].x-x)+sq(v[0].y-y);
    for(int i=1;i<n;i++){
        double d=sq(v[i].x-x)+sq(v[i].y-y);
        if(d<minD){best=i;minD=d;}
    }
    return best;
}
