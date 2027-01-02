// Same material lattice as Slab. No temporal interpolation: evaluate each
// vertex from the live 41x61 layers and 193x257 parcel fields.
#include <cmath>
#include <algorithm>
using namespace std;
namespace {
template<int W,int H> struct Sample {
 int i;
 double a,b;
 Sample(double x,double y){
   x=clamp(x,0.,double(W-1));y=clamp(y,0.,double(H-1));
   int j=min(int(x),W-2),k=min(int(y),H-2);
   i=k*W+j;a=x-j;b=y-k;
 }
 double operator()(const double *f)const{
   f+=i;
   return ((1-a)*f[0]+a*f[1])*(1-b)+((1-a)*f[W]+a*f[W+1])*b;
 }
};
double sat(double x){return clamp(x,0.,1.);}
double sq(double x){return x*x;}
constexpr double dough[]={.435,.184,.047},baked[]={.80,.395,.130};
constexpr double red[]={.36,.008,.025},silk[]={1.,.748,.20},white[]={.96,.83,.56};
}
extern "C" void crust(const double *x,const double *y,const double *noise,const double *broad,
 const double *warp,const double *pulp,const double *chips,const double *depth,
 const double *fruit,const double *cust,const double *df0,const double *dc0,
 const double *mass,const double *set,const double *edge,const double *brown,
 const double *water,const double *water0,const double *T,const double *ft,const double *ct,
 double *z,double *top,double *temperature,double *syrup,double *rf,double *rc,
 double *df,double *dc,double *done,unsigned char *wet,double conversion,double wet_limit,int raw){
 #pragma omp parallel for num_threads(3) schedule(static)
 for(int j=0;j<193;j++)for(int i=0;i<257;i++){
  int k=j*257+i;
  Sample<61,41> cell(i*60./256,j*40./192);
  Sample<257,193> at((x[k]+.148)*256/.296,(y[k]+.098)*192/.196);
  double F=at(fruit),C=at(cust);
  df[k]=at(df0);dc[k]=at(dc0);
  double f=1-exp(-max(0.,F-.019)*9),c=1-exp(-max(0.,C-.006)*26);
  double upper=.5+.5*tanh((df[k]-dc[k])*7+c-f);
  double r=rf[k]=f-f*c*upper,s=rc[k]=c-f*c*(1-upper);
  Sample<61,41> offset((x[k]+.148)*60/.296,(y[k]+.098)*40/.196);
  double ratio=1.;
  if(!raw){
   auto retained=[&](int n){return water[n]/max(water0[n],1.e-12);};
   int n=offset.i;double a=offset.a,b=offset.b;
   ratio=((1-a)*retained(n)+a*retained(n+1))*(1-b)
        + ((1-a)*retained(n+61)+a*retained(n+62))*b;
  }
  double glaze=syrup[k]=sat((r+.72*s)*1.47)*sat((ratio-.067)/.29);
  double D=done[k]=cell(set),h=cell(mass)*conversion,e=cell(edge),cr=cell(brown);
  double dry=D*(1.-.88*glaze)*sat((1.-ratio)*1.65);
  double crease=dry?exp(-sq((warp[k]+.29*broad[k]+.11*pulp[k]+.79*s-.67*r)/.114))*dry:0.;
  double ridge=dry?exp(-sq((e-.58)/.21))*dry:0.;
  double pores=sat((-noise[k]-1.14)*.77)*dry;
  double crumb=.089*broad[k]-.37*pores-.43*crease+.033*noise[k]+.057*ridge;
  double v=h*(1+.43*D)+.0034*tanh((F+C)*3.6);
  v+=D*(.0013*e+.00052*broad[k]+.000245*noise[k]*(1-.83*glaze)-.0031*r-.00135*s)+.00033*warp[k];
  v+=glaze*(.00031*pulp[k]+.00033*(1-r))+.0011*ridge-.00160*crease-.00071*pores;
  wet[k]=h>wet_limit;
  z[k]=wet[k]?max(.00001,v)*sat(h/.001):0.;
  temperature[k]=raw && r>.59?offset(ft):raw && s>.53?offset(ct):cell(T);
  double chip=sat((chips[k]-.012)*80)*(depth[k]>.82)*.77;
  for(int d=0;d<3;d++){
   double t=(dough[d]+(baked[d]-dough[d])*D)*(1.-.48*cr);
   t=t*(1-r-s)+red[d]*(.90+.21*broad[k]+.15*pulp[k])*r+silk[d]*(1.+.046*pulp[k])*s;
   t*=1.+(D*crumb+.041*broad[k]);
   top[3*k+d]=t+(white[d]-t)*chip;
  }
 }
}
