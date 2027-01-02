// Inverse projections of measured bevel segments. The caller owns distinct
// outputs for each tissue. Sampling uses the exact original grid positions.
#include <algorithm>
#include <cmath>
extern "C" double contact_depth(int n,int samples,const double* xyz,const double* p,
    const double* axis,const double* span,const double* edge,const double* width,double* depth){
    double peak=0.;
    for(int k=0;k<n;k++){
        const double* v=xyz+3*k;
        const double x=v[0]-p[0],y=v[1]-p[1];
        const double along=x*axis[0]+y*axis[1];
        double d=0.;
        if(std::abs(x*axis[1]-y*axis[0])<.0054 && along>=span[0] && along<=span[samples-1]){
            int i=int(std::upper_bound(span,span+samples,along)-span)-1;
            double z=edge[3*i+2];
            if(i+1<samples && span[i]!=along)
                z+=((edge[3*(i+1)+2]-z)/(span[i+1]-span[i]))*(along-span[i]);
            d=std::clamp(v[2]-z,0.,width[k]);
        }
        depth[k]=d;peak=std::max(peak,d);
    }
    return std::min(2.25,105.*peak);
}
