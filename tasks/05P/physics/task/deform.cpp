// Same material-space profile as channel.py. Output is the native float32 USD mesh.
#include <algorithm>
#include <cmath>

inline double clip(double q){return std::min(1.,std::max(0.,q));}
extern "C" void deform(int n,int plug,int film,int severed,int inside,double height,
                      double tip,double stroke,double water,double split,
                      const double* bounds,const double* xyz,const double* center,
                      const double* normal,float *out) {
    const double bevel=bounds[0],length=bounds[1],p_set=bounds[2],wall=bounds[3],bore_set=bounds[4],radius=bounds[5];
    for(int k=0;k<n;k++){
        const double *p=xyz+3*k;
        double x=p[0],y=p[1],z=p[2];
        double cut=severed?1.:clip((z-height+stroke)/bevel);
        double q=(inside && z<tip+length)?clip((z-tip)/bevel):0.;
        double r=std::sqrt(x*x+y*y);
        if(plug){
            double d=std::max(p_set*cut,wall*q);
            y+=split*std::max(.25*cut,clip(q*20))*clip(1.-std::abs(y)/.003);
            double scale=(r-d*clip((r-.007)/.006))/std::max(1.e-12,std::sqrt(x*x+y*y));
            double mult=1.+(scale-1.)*clip((r-.005)/.002);
            x*=mult;y*=mult;
        }else{
            double d=std::max(bore_set*cut,(wall+.000025)*q);
            double mult=1.+d*clip(1.-(r-radius)/.006)/r;
            x*=mult;y*=mult;
        }
        double a=0.;
        if(film)a=water*(1.+.32*std::cos(1590.*x+2310.*y)*std::sin(2800.*z));
        out[3*k]=float(x-center[0]+a*normal[0]);
        out[3*k+1]=float(y-center[1]+a*normal[1]);
        out[3*k+2]=float(z-center[2]+a*normal[2]);
    }
}

// Exact upright-board specialization of Task.substep. Return without writing if
// the drawer, lid rim or a tipped wedge requires the general support calculation.
extern "C" int board(const double* p,const double* v,const double* rotation,
                     const double* center,const double* mass,const double* wet,
                     double* F,double* normal,double* friction,double dt,double by) {
    for(int i=0;i<22;i++) {
        if(std::abs(std::abs(p[3*i])-.442)<.132 && std::abs(p[3*i+1]-by)<.106)return 0;
        if(i<20 && i%10<8 && std::abs(rotation[9*i+8])<.999 && p[3*i+2]<.062)return 0;
        if(i>=20 && std::abs(p[3*i]-p[84])<.13 && std::abs(p[3*i+1]-p[85])<.09)return 0;
    }
    for(int i=26;i<28;i++)
        if(std::abs(std::abs(p[3*i])-.442)<.003 && std::abs(p[3*i+1]-by)<.003)return 0;
    for(int i=0;i<29;i++){
        int j=i*3;
        double bottom=p[j+2]-center[j+2];
        if(i==26 || i==27)bottom-=.009;
        double gap=bottom-(i>=26?-.016:0.);
        double predicted=v[j+2]+dt*(F[j+2]/mass[i]-9.81);
        double n=std::max(0.,-gap/dt-predicted)*mass[i]/dt;
        normal[i]=n; F[j+2]+=n;
        double a=-(v[j]+dt*F[j]/mass[i])*mass[i]/dt;
        double b=-(v[j+1]+dt*F[j+1]/mass[i])*mass[i]/dt;
        double scale=std::min(1.,n*(wet[i]>0?.34:.52)/(std::sqrt(a*a+b*b)+1.e-20));
        friction[2*i]=a*scale;friction[2*i+1]=b*scale;
    }
    return 1;
}

// Row/column derivatives match the original tissue lattice in art.scene.
// Use the exact float coordinates submitted to USD. Preserve winding and
// use one-sided derivatives at a rim. The two outputs change atomically.
extern "C" void lattice_normals(int rows, int cols, int sign,
                                const float *xyz, float *normal) {
    for(int i=0;i<rows;i++) for(int j=0;j<cols;j++){
        const int k=3*(i*cols+j);
        const int left = j>0 ? k-3 : k;
        const int right= j+1<cols ? k+3 : k;
        const int above= i>0 ? k-3*cols : k;
        const int below= i+1<rows ? k+3*cols : k;
        double u[3],v[3],n[3],nn=0.;
        for(int c=0;c<3;c++){
            u[c]=(double(xyz[right+c])-xyz[left+c])*((j>0 && j+1<cols)?.5:1.);
            v[c]=(double(xyz[below+c])-xyz[above+c])*((i>0 && i+1<rows)?.5:1.);
        }
        for(int c=0;c<3;c++){
            int a=(c+1)%3,b=(c+2)%3;
            n[c]=u[a]*v[b]-u[b]*v[a];
            nn+=n[c]*n[c];
        }
        double length=std::max(1.e-15,std::sqrt(nn));
        for(int c=0;c<3;c++)normal[k+c]=float(sign*n[c]/length);
    }
}
