// Evaluate the sensor-only material in the same unconstrained (linear RGB)
// coordinates as the original scene. No references to simulation state.
#include <algorithm>
#include <cstddef>
#include <cmath>
extern "C" void patina(
    int n, const double* __restrict t, double den, double beta, double film,
    double w_up, double w_down, double* __restrict out) {
    constexpr double cooked[3]={.93,.865,.739}, seared[3]={.304,.105,.023}, tint[3]={.21,.30,.35};
    for (int i=0; i<n; ++i,t+=11,out+=3) {
        const double grain=t[3];
        const double wet=(w_up*t[9]+w_down*(1.-t[9]))*t[10];
        const double brown=std::clamp(beta*t[6]*t[4],0.,.99);
        for (int j=0; j<3; j++) {
            const double base=(t[j]*(1-den)+cooked[j]*grain*den)*(1.+t[5]*film);
            const double color=base*(1.-brown)+seared[j]*brown*grain;
            out[j]=std::clamp(color*(1-wet*tint[j])*t[7],0.,1.);
        }
    }
}
