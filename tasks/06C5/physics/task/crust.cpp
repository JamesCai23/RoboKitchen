// Full density rind and contact-side geometry in loaf coordinates.
// Identical 80^2 periodic floating-point noise tables to surface.section.
#include <algorithm>
#include <cmath>
using namespace std;
inline double unit(double x){return clamp(x,0.,1.);}
inline double blend(double a,double b,double w){return a+(b-a)*w;}
inline double square(double x){return x*x;}
inline double lerp(const double *s,double x){
    double f=clamp((x+.1)*400.,0.,80.);
    int i=min(79,int(f));
    return blend(s[i],s[i+1],f-i);
}
inline double texture(const float* g,double x,double y){
    int i=floor(x),j=floor(y);
    x-=i;y-=j;
    i=(i+8000)%80;j=(j+8000)%80;
    const float *a=g+80*i,*b=g+80*((i+1)%80);
    int l=(j+1)%80;
    return float(blend(blend(a[j],a[l],y),blend(b[j],b[l],y),x));
}
extern "C" void crust(int ny,int nx,const double *s,const double* u,const double *Y,
 const float *fields,const double* groove,const double *brown,
 float *top,float *color,float *sole,float *under,unsigned char *col){
    const double R=s[0],height=s[1],crack=s[2],K=s[3],edge=s[4],w=.0024+.010*crack;
    const double whole=s[5],dry=s[6],hyd=s[7],milk=s[8],gas=s[9],dust=min(.82,s[10]*.21);
    const double white[]={.92,.84,.73},meal[]={.54,.37,.218},wet[]={.46,.267,.119},
      liquid[]={.995,.935,.83},tan[]={.67,.326,.095},dark[]={.221,.061,.013},
      pale[]={.88,.786,.62},bottom[]={.61,.414,.25},charred[]={.16,.041,.012};
    #pragma omp parallel for num_threads(3) schedule(static)
    for(int i=0;i<ny;i++){
        double y=Y[i],width=sqrt(max(0.,R*R-y*y)),dzy=lerp(groove+81,y);
        for(int j=0;j<nx;j++){
            int n=i*nx+j,m=i*nx+nx-1-j;
            double x=u[j]*width,q=(x*x+y*y)/(R*R);
            auto mt=[&](int k,double r){return texture(fields+6400*k,x/r,y/r);};
            double f=tanh(mt(0,.00082)),l=tanh(mt(1,.0101));
            double r=.45*tanh(mt(2,.00225))+.29*f+.26*l;
            x*=1+.023*tanh(mt(3,.021))+.008*l;
            double gouge=0;
            if(s[11]>0){
                double a=lerp(groove,x)*exp(-pow(abs((y+.0029*l+.0004*r)/w),1.4));
                double b=dzy*exp(-pow(abs((x-.0027*l+.00035*r)/w),1.4));
                gouge=max(a,b);
            }
            double wall=unit(gouge/.012);
            int c=wall>.35?3:q>.76?2:q>.45?4:q>.17?1:0;
            col[n]=c;
            double z=height*pow(max(0.,1-q),.31)*(1+.027*l+.032*tanh(mt(4,.020))+.018*r);
            z+=unit(z/.012)*(.00065*tanh(mt(5,.0033))+.00020*f);
            z+=crack*.0033*wall*(1-wall)*4*l-gouge*(1+.25*crack);
            if(K>0)z-=K*exp(-square((y-edge)/.0014));
            top[n*3]=x;top[n*3+1]=y;top[n*3+2]=max(.00004,z);
            sole[m*3]=x;sole[m*3+1]=y;sole[m*3+2]=.00032*unit(.6+f)*(1-square(u[j]))*unit((sqrt(x*x+y*y)-.009)/.007);
            double integrate=whole*unit(.5+(.5-dry*.49)*tanh(240*(x+y*.25)));
            double pool=unit(milk*2-145*(x*x+y*y)+r*.31)*(1-hyd);
            double B=unit(brown[5*c+4]*1.05*(1-.57*wall)+.18*r*gas);
            double flour=dust>0?unit((mt(6,.011)*.47+f*.67+r*.45-.42)*2.3)*(1-wall)*dust:0.;
            for(int k=0;k<3;k++){
                double base=blend(blend(white[k],meal[k],integrate),wet[k],hyd*.72);
                double roast=blend(tan[k],dark[k],unit(B*1.21-.42+.49*r+.10*f));
                base=blend(blend(base,liquid[k],pool),roast,unit(B*1.5));
                color[n*3+k]=clamp(blend(base*(1+.36*r+.14*f),pale[k],flour),.001,1.);
                under[m*3+k]=blend(bottom[k],charred[k],unit(brown[c*5]+.34*r));
            }
        }
    }
}
