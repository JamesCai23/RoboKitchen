// Evaluate the cached cut-face coordinates under measured shrinkage and
// rendering, live cut-unit orientation, browning and glaze coverage.
#include <algorithm>
#include <cmath>
extern "C" void protein(int count,int samples,const double*profile,const double*state,
                         double*xyz,double*color,double*bottom){
    for(int i=0;i<count;i++){
        auto v=state+i*9;
        double minz=1.e100;
        double a=std::sin(v[3]),b=std::cos(v[3]),s=std::sin(v[4]),c=std::cos(v[4]);
        for(int j=0;j<samples;j++){
            int id=i*samples+j;
            auto p=profile+id*14;
            double shrink=1.-v[5]*.16;
            double pull=1.-(.047+.045*p[3])*v[6];
            double x=p[0]*shrink*pull, y=p[1]*shrink*pull;
            double z=p[2]*shrink-std::max(0.,p[2])*((.05+.045*p[3])+.17*v[6]*(1.-p[4]));
            double rx=x*b-y*a;
            xyz[id*3]=rx*c+z*s+v[0];
            xyz[id*3+1]=x*a+y*b+v[1];
            xyz[id*3+2]=z*c-rx*s+v[2];
            minz=std::min(minz,xyz[id*3+2]);
            double crust=p[11]*v[7],glaze=v[8]*p[13];
            for(int k=0;k<3;k++){
                double col=std::clamp((p[5+k]+p[8+k]*crust)*p[12],.007,.99);
                color[id*3+k]=col*(1.-glaze)+glaze*(k==0?.81:k==1?.497:.174);
            }
        }
        bottom[i]=minz;
    }
}

// A single contiguous pass instead of six strided NumPy reductions.
extern "C" void extrema(int count,const float *pts,float *bounds){
    float a=pts[0],b=pts[1],c=pts[2],x=a,y=b,z=c;
    for(int i=1;i<count;++i){
        auto p=pts+3*i;
        a=std::min(a,p[0]);b=std::min(b,p[1]);c=std::min(c,p[2]);
        x=std::max(x,p[0]);y=std::max(y,p[1]);z=std::max(z,p[2]);
    }
    bounds[0]=a;bounds[1]=b;bounds[2]=c;
    bounds[3]=x;bounds[4]=y;bounds[5]=z;
}
