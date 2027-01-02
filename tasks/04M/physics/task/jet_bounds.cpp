// 04M. Group consecutive triangles without reordering for equal-distance ties.
// Axis-aligned bounds are computed anew from this exposure's actual mesh.
#include <algorithm>
#include <array>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <limits>

struct Box {
    double lo[3], hi[3];
    Box() {
        for(int i=0;i<3;++i) {
            hi[i]=-std::numeric_limits<double>::infinity();
            lo[i]=-hi[i];
        }
    }
    void include(const double* p) {
        for(int i=0;i<3;++i) {
            lo[i]=std::min(p[i],lo[i]); hi[i]=std::max(p[i],hi[i]);
        }
    }
    bool covers(const double* p, double tol) const {
        return p[2]+tol>=lo[2] && p[2]-tol<=hi[2] &&
               p[0]>=lo[0]-tol && p[0]<=hi[0]+tol &&
               p[1]>=lo[1]-tol && p[1]<=hi[1]+tol;
    }
};

extern "C" std::int64_t select_faces(const double* triangles, int faces,
        const double* hits, const double* tolerances, int points,
        std::int64_t* out_pixels, std::int64_t* out_faces, std::int64_t capacity) {
    try {
        constexpr int group=32;
        std::vector<Box> bounds(faces);
        std::vector<Box> ranges((faces+group-1)/group);
        for(int i=0;i<faces;++i) {
            auto& b=bounds[i];
            for(int j=0;j<3;++j)b.include(triangles+9*i+3*j);
            auto& range=ranges[i/group];
            range.include(b.lo);range.include(b.hi);
        }
        std::int64_t n=0;
        for(int i=0;i<points;++i) {
            const double* p=hits+3*i;
            double t=tolerances[i];
            for(int j=0;j<faces;j+=group) {
                if(!ranges[j/group].covers(p,t))continue;
                int end=std::min(j+group,faces);
                for(int k=j;k<end;++k) {
                    if(!bounds[k].covers(p,t))continue;
                    if(n<capacity){out_pixels[n]=i;out_faces[n]=k;}
                    ++n;
                }
            }
        }
        return n;
    } catch(...) {return -1;}
}
