// Shared CPU / CUDA surface evaluation. Uses only the current solver snapshot.
#pragma once
#include <cmath>
#include <algorithm>
#ifdef __CUDACC__
#define LOCAL __device__ inline
#else
#define LOCAL inline
using std::min;
using std::max;
#endif

struct SampleField {
    double temperature,height,bump[3];
    float color[3],film;
};
LOCAL double unit(double a){return min(1.,max(0.,a));}
LOCAL void evaluate(const float *verts,int k,const int *ids,const double *dist,
                    const double *mix,const double *axes,const double *base,
                    int label,bool paleWhite, SampleField &result){
    constexpr int fields=27;
    double total=0,wt[8],M[fields]={};
    for(int j=0;j<k;j++){
        double x=dist[j]/.0041;
        wt[j]=exp(-.5*x*x);
        total+=wt[j];
    }
    for(int j=0;j<k;j++){
        const double *p=mix+fields*ids[j];
        double w=wt[j]/max(1.e-9,total);
        for(int q=0;q<fields;q++)M[q]+=w*p[q];
    }
    result.temperature=M[6];
    result.height=0;
    result.bump[0]=result.bump[1]=result.bump[2]=0;
    double cooked=M[11],dairy=M[13],yolk=unit(M[12]*6),fat=unit(M[14]);
    double firm=M[21],loss=min(.20,max(0.,M[16]/max(1.e-30,M[7])));
    double film=min(.45,max(.070,.104+.021*firm+loss*2.4-.043*fat));
    double pale=0,shade=1;
    if(axes){
    double weights[8],sum=0;
    for(int j=0;j<k;j++){
        double d=dist[j]/.0106;
        double a=max(0.,1-d*d);
        weights[j]=a*a*a*a;
        sum+=weights[j];
    }
    double seam=0,ridge=0,crease=0,grain=0,wrinkle=0,bump[3]={};
    for(int j=0;j<k;j++){
        double w=weights[j]/=max(1.e-10,sum);
        if(!w)continue;
        int id=ids[j];
        const double *p=mix+fields*id,*a=axes+9*id,*b=base+3*id;
        for(int l=0;l<j;l++)if(mix[fields*ids[l]+22]!=p[22])seam+=w*weights[l];
        double u=verts[0]-p[0],v=verts[1]-p[1],q=verts[2]-p[2];
        double x=b[0]+(u*a[0]+v*a[3]+q*a[6]);
        double y=b[1]+(u*a[1]+v*a[4]+q*a[7]);
        double z=b[2]+(u*a[2]+v*a[5]+q*a[8]);
        double phase=352*x+161*z+1.35*sin(224*y-132*z)+.31*sin(502*x+339*y);
        double curl=sin(phase+.52*cos(phase));
        ridge+=w*curl;
        crease+=w*exp(-4.9*(1+curl));
        grain+=w*sin(1264*x+438*y+784*z+1.4*sin(481*y-220*x));
        wrinkle+=w*cos(1854*y-932*z+.86*sin(1492*x+422*z));
        double cx=cos(2600*x+541*y+1200*z+1.6*sin(950*y));
        double cy=cos(2910*y-1070*z+.96*sin(1700*x+780*z));
        double gx=.124*cx,gy=.091*cy+.055*cx*cos(950*y),gz=.06*cx-.033*cy;
        for(int l=0;l<3;l++)bump[l]+=w*(a[3*l]*gx+a[3*l+1]*gy+a[3*l+2]*gz);
    }
        seam=min(4*seam,1.);
        const double shear=unit(M[19]*87+M[23]*.21);
        const double relief=unit((cooked-.12)*1.65)*(.72+.28*shear);
        result.height=relief*(.00108*ridge-.00086*crease+.00031*grain+
                              .00016*wrinkle-.00109*seam+.00039);
        for(int j=0;j<3;j++)result.bump[j]=relief*bump[j];
        double mobile=unit(.90-2.9*loss-.26*firm+.24*fat+.18*crease+.14*seam-
                           .14*ridge+.13*grain+.10*wrinkle);
        film=min(.48,max(.064,.068+.16*pow(1-mobile,1.35)+.21*unit((loss-.009)/.10)));
        pale=relief*(.08+.16*ridge+.11*shear+.10*grain+.12*firm);
        shade+=relief*(.048*wrinkle+.052*grain-.085*seam-.075);
    }
    result.film=film;
    const double albumen[3]={.72,.625,.315},cream[3]={.83,.794,.676};
    const double liquid[3]={.89,.526,.086},set[3]={.938,.674,.181};
    const double sac[3]={.82,.207,.009},butter[3]={.907,.724,.29};
    const double light[3]={.945,.854,.834},edge[3]={.90,.696,.329};
    const double brown[3]={.225,.067,.009},white[3]={1.18,1.26,1.45};
    for(int j=0;j<3;j++){
        double c=albumen[j]*(1-dairy)+cream[j]*dairy;
        c=c*(1-yolk)+yolk*(liquid[j]*(1-cooked)+set[j]*cooked);
        if(label==1)c=sac[j];
        if(label==2)c=butter[j];
        c=((c*.97*light[j])*(1-pale)+edge[j]*pale)*shade;
        double dark=min(.94,max(0.,M[17]));
        c=c*(1-dark)+dark*brown[j];
        result.color[j]=paleWhite?min(c*white[j],1.):c;
    }
}
