// Orthographic diagnostic rasterizer. XYZ are pixel space, +Z toward the viewer.
// Output channels: depth, material displacement (mm), diffuse shading.
#include <algorithm>
#include <cmath>

extern "C" void surface(int width, int height, float* buffer, const float* vertices,
                        int count, const int* faces) {
    while (count--) {
        auto a = vertices + 4 * *faces++;
        auto b = vertices + 4 * *faces++;
        auto c = vertices + 4 * *faces++;
        float x=b[0]-a[0], y=b[1]-a[1], z=b[2]-a[2];
        float u=c[0]-a[0], v=c[1]-a[1], w=c[2]-a[2];
        float nx=y*w-z*v, ny=z*u-x*w, det=x*v-y*u;
        if (std::abs(det)<1.e-7f) continue;
        float scale=std::sqrt(nx*nx+ny*ny+det*det);
        float light=(.8f*det-.34f*nx-.48f*ny)/scale;
        if (det<0) light=-light;
        int x0=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]})));
        int x1=std::min(width-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
        int y0=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]})));
        int y1=std::min(height-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
        for (int j=y0;j<=y1;++j) for (int i=x0;i<=x1;++i) {
            float s=((i-a[0])*v-(j-a[1])*u)/det;
            float t=(x*(j-a[1])-y*(i-a[0]))/det;
            if(s<0 || t<0 || s+t>1) continue;
            auto dst=buffer+3*(j*width+i);
            float depth=a[2]+s*z+t*w;
            if (depth<dst[0]) continue;
            dst[0]=depth;
            dst[1]=a[3]+s*(b[3]-a[3])+t*(c[3]-a[3]);
            dst[2]=.58f+.47f*std::max(0.f,light);
        }
    }
}
