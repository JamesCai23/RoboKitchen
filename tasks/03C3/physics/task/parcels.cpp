// One instance of each piece, with the original mesh, UV irregularities,
// colour fields and per-piece orientation. No temporal resampling.
#include <algorithm>
#include <cmath>
extern "C" void form(int count,int stride,const double *state,const double *p,
                     const double *feature,const double *raw,const double *cooked,
                     float *xyz,float *color,double *gaps){
    for(int i=0;i<count;i++,state+=26){
        // dimensions, spin, relief, pivot, offset, rotation, two optical
        // weights, temperature and (only for bound solids) cup constraints.
        const double *r=state+12;
        double radial=1.,bottom=1.;
        if(color)for(int k=i*stride*3;k<(i+1)*stride*3;k++)
            color[k]=raw[k]*state[21]+(cooked?cooked[k]*state[22]:0.);
        if(!xyz)continue;
        for(int k=i*stride;k<(i+1)*stride;k++){
            const double a=p[3*k]*state[0],b=p[3*k+1]*state[1];
            const double x=state[3]*a-state[4]*b,y=state[4]*a+state[3]*b;
            const double z=p[3*k+2]*state[2]+(feature?feature[k]*state[5]:0.);
            if(state[24]>0){
                double h=z+state[11];
                double wall=state[25]<0?.95:.65+.29*std::clamp((h-.006)/(state[25]-.006),0.,1.);
                radial=std::min(radial,state[24]*wall*std::cos(3.141592653589793/72)-.00025-
                              std::hypot(x+state[9],y+state[10]));
                bottom=std::min(bottom,h-(state[25]<0?.004:.006));
            }
            for(int j=0;j<3;j++){
                auto row=r+3*j;
                xyz[3*k+j]=(x*row[0]+y*row[1]+z*row[2])+state[6+j];
            }
        }
        gaps[2*i]=radial;gaps[2*i+1]=bottom;
    }
}
