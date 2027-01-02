// Bilinear quarter-cell samples used by the existing counter film camera.
// This replaces only the fixed order-1 interpolation in the optical field.
#include <cstddef>
#include <algorithm>
extern "C" void wet4(int h,int w,const double *field,const double *pin,
                     const bool *supported,double *out){
    const int H=4*(h-1)+1,W=4*(w-1)+1;
    for(int j=0;j<H;j++){
        const int a=j/4,b=std::min(a+1,h-1);
        const double v=.25*(j%4);
        for(int i=0;i<W;i++){
            const int x=i/4,y=std::min(x+1,w-1);
            const double u=.25*(i%4);
            const std::size_t p=std::size_t(j)*W+i;
            double q=0;
            q+=field[a*w+x]*(1-v)*(1-u);
            q+=field[a*w+y]*(1-v)*u;
            q+=field[b*w+x]*v*(1-u);
            q+=field[b*w+y]*v*u;
            out[p]=supported[p]?q*pin[p]:0;
        }
    }
}
