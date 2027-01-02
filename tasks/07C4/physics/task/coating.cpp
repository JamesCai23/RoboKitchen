// Same float32 BRDF input as geometry.py. Keep the previous colors of
// unchanged meshes; each dirty span is recomputed from its original pigment.
#include <algorithm>
#include <cstdint>
extern "C" void coat_vertices(const int64_t* dirty, int64_t count,
    const int64_t* edges, const float* weight, const float* dither,
    const float* base, const float* delta, float* rgb) {
    for (int64_t j=0; j<count; ++j) {
        const int64_t mesh=dirty[j];
        const float w=weight[mesh];
        for (int64_t p=edges[mesh]; p<edges[mesh+1]; ++p) {
            const float f=std::min(w*dither[p],.87f);
            for (int channel=0; channel<3; ++channel) {
                const int64_t k=3*p+channel;
                rgb[k]=base[k]+delta[k]*f;
            }
        }
    }
}
