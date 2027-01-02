// Damped equal-mass contact projection of a single wet layer, in metres.
#include <algorithm>
#include <cmath>

extern "C" int project_pulp(double *xy, int count) {
    if (!xy || count < 2 || count > 64) return -1;
    constexpr double cutoff2 = .00339 * .00339;
    for (int iteration = 0; iteration < 50; ++iteration) {
        double left[64][2]{}, right[64][2]{};
        bool contact = false;
        for (int i = 0; i < count; ++i) {
            for (int j = i + 1; j < count; ++j) {
                const double dx = xy[2*i] - xy[2*j];
                const double dy = xy[2*i+1] - xy[2*j+1];
                const double d2 = dx*dx + dy*dy;
                if (d2 >= cutoff2) continue;
                contact = true;
                const double gain = (.00340/std::sqrt(std::max(1e-20,d2))-1.)*.46;
                left[i][0] += dx*gain;
                left[i][1] += dy*gain;
                right[j][0] += dx*gain;
                right[j][1] += dy*gain;
            }
        }
        if (!contact) return iteration;
        for (int i = 0; i < count; ++i) {
            xy[2*i] += left[i][0]-right[i][0];
            xy[2*i+1] += left[i][1]-right[i][1];
        }
    }
    return 50;
}
