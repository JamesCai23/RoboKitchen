// Supplement the RTX depth buffer only at calibrated thermal sample centres.
// Points are the world-space float32 USD vertices. The 4x4 USD camera pose
// uses row vectors. Optical distance is -Z in the camera frame, in metres.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Screen { double u, v, inv; };

extern "C" void first_hit(const float *p, int points, const int32_t *tri, int count,
                          const double *pose, double fx, int width, int height,
                          uint32_t prim, float *depth, uint32_t *mask, int32_t *hit) {
    std::vector<Screen> projected(points);
    for (int i=0; i<points; ++i) {
        const double x=p[3*i]-pose[12], y=p[3*i+1]-pose[13], z=p[3*i+2]-pose[14];
        auto axis=[&](int j) { return x*pose[j]+y*pose[j+1]+z*pose[j+2]; };
        double d=-axis(8);
        // All active patches are wholly in front of the near plane or
        // outside the viewing frustum in the assigned cameras.
        if (d < .012) continue;
        projected[i]={((4*width-1)*.5-2+fx*axis(0)/d)*.25,
                      ((4*height-1)*.5-2-fx*axis(4)/d)*.25, 1./d};
    }
    for (int t=0; t<count; ++t) {
        const Screen a=projected[tri[3*t]], b=projected[tri[3*t+1]], c=projected[tri[3*t+2]];
        if (!a.inv || !b.inv || !c.inv) continue;
        int left=std::max(0.,std::ceil(std::min({a.u,b.u,c.u})));
        int right=std::min(double(width-1),std::floor(std::max({a.u,b.u,c.u})));
        if (right<left) continue;
        int top=std::max(0.,std::ceil(std::min({a.v,b.v,c.v})));
        int bottom=std::min(double(height-1),std::floor(std::max({a.v,b.v,c.v})));
        if (bottom<top) continue;
        double bu=b.u-a.u, bv=b.v-a.v, cu=c.u-a.u, cv=c.v-a.v;
        double det=bu*cv-bv*cu;
        if (std::abs(det)<1e-15) continue;
        for (int v=top; v<=bottom; ++v) for (int u=left; u<=right; ++u) {
            double wb=((u-a.u)*cv-(v-a.v)*cu)/det;
            double wc=((v-a.v)*bu-(u-a.u)*bv)/det;
            double wa=1.-wb-wc;
            if (std::min({wa,wb,wc}) < -1e-10) continue;
            // Perspective-correct interpolation. Test both sides and
            // retain the nearest of the water facets and native scene.
            float d=1./(wa*a.inv+wb*b.inv+wc*c.inv);
            int i=v*width+u;
            if (d>35. || (depth[i]>0.f && d>=depth[i])) continue;
            depth[i]=d;
            mask[i]=prim;
            hit[i]=t;
        }
    }
}
