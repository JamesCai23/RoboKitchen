// Energy and positional gradient on a regular lattice split into Kuhn tetrahedra.
// Positions in mm, stresses in MPa, forces in N and energies in mJ.
#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
#include <limits>

using Vec = Eigen::Vector3d;
using Mat = Eigen::Matrix3d;

namespace {
// Hex corners numbered x + 2*y + 4*z. Every tetra traverses one unit
// edge along each material axis. Barycentric gradients are their differences.
constexpr int perm[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
inline Mat deformation(const double *x, const int *v, const int *axes, double inv_h) {
    Mat F;
    int a=0;
    for(int u=0;u<3;u++){
        int j=axes[u], b=a+(1<<j);
        F.col(j)=(Eigen::Map<const Vec>(x+3*v[b])-Eigen::Map<const Vec>(x+3*v[a]))*inv_h;
        a=b;
    }
    return F;
}
}

// Propagate no C++ allocations or exceptions across this boundary. All buffers
// have native contiguous layout, checked by the Python wrapper.
extern "C" double elastic(int n, double pitch, const int *cells,
        const double *material, const double *x, const double *old, double dt,
        double *grad, double *values) {
    double energy=0, dissipation=0, lowest=std::numeric_limits<double>::infinity(), vol=0;
    const double v0=pitch*pitch*pitch/6.;
    for(int i=0;i<n;i++){
        const int *v=cells+8*i;
        const double *p=material+4*i;
        const double mu=p[0], lambda=p[1], shrink=p[2], eta=p[3];
        const double scale=1./(pitch*shrink);
        const double volume=v0*shrink*shrink*shrink;
        for (auto &axes : perm){
            const Mat F=deformation(x,v,axes,scale);
            Mat cofactor;
            cofactor.col(0)=F.col(1).cross(F.col(2));
            cofactor.col(1)=F.col(2).cross(F.col(0));
            cofactor.col(2)=F.col(0).cross(F.col(1));
            const double J=cofactor.col(0).dot(F.col(0));
            lowest=std::min(lowest,J);
            vol+=J*volume;
            // A C1 continuation permits optimizer trial points outside the
            // domain. The host rejects accepted steps near this branch.
            constexpr double floor=0.20;
            double logJ=std::log(std::max(J,floor));
            double dlog=1./std::max(J,floor);
            if (J<floor) logJ+=(J-floor)/floor;
            energy+=volume*(0.5*mu*(F.squaredNorm()-3.)-mu*logJ+0.5*lambda*logJ*logJ);
            Mat P=mu*F+((lambda*logJ-mu)*dlog)*cofactor;
            if (dt>0. && eta>0.) {
                const Mat B=deformation(old,v,axes,scale);
                const Mat dC=F.transpose()*F-B.transpose()*B;
                dissipation+=volume*eta/(8.*dt)*dC.squaredNorm();
                P+=eta/(2.*dt)*(F*dC);
            }
            P*=volume*scale;
            int a=0;
            for(int j:axes){
                int b=a+(1<<j);
                Eigen::Map<Vec> ga(grad+3*v[a]),gb(grad+3*v[b]);
                ga-=P.col(j);
                gb+=P.col(j);
                a=b;
            }
        }
    }
    values[0]=energy;
    values[1]=dissipation;
    values[2]=lowest;
    values[3]=vol;
    return energy+dissipation;
}
