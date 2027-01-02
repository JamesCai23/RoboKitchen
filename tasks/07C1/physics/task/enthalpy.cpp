// 3 finite volumes in each material column. Units g, C, J, s, W/K.
// A boiling node has a fixed temperature but an unknown vapour flux. Once
// free water is exhausted the remaining energy heats just solids and oil.
// Solve all three nodes at the same new time including flux into neighbours.
#include <algorithm>
#include <cmath>
extern "C" int heat_columns(int n, double dt, double* t, double* water,
                            const double* solids, const double* links,
                            const double* h, const double* source,
                            double* vap, double* energy){
    constexpr double cw=4.18, cs=1.76, L=2257., boiling=100.;
    for(int i=0;i<n;i++){
        // Storage order face 0, face 1, moist centre.
        double dry[3],w[3],c[3],rhs[3],diag[3],newT[3],ev[3]={};
        int state[3]={};
        double k0=dt*links[i], k1=dt*links[n+i];
        double conduct[3]={k0,k1,k0+k1};
        for(int j=0;j<3;j++){
            int id=i+j*n;
            dry[j]=cs*solids[id]; w[j]=water[id]; c[j]=dry[j]+cw*w[j];
            rhs[j]=c[j]*t[id]+dt*source[id]; diag[j]=c[j]+dt*h[id]+conduct[j];
        }
        for(int it=0;;it++){
            if(it==12) return i+1;
            double d[3],b[3];
            for(int j=0;j<3;j++){
                d[j]=diag[j];b[j]=rhs[j];
                if(state[j]==1){d[j]=1.;b[j]=boiling;}
                if(state[j]==2){d[j]-=cw*w[j]; b[j]-=w[j]*(L+cw*boiling);}
            }
            double a0=state[0]==1?0:k0, a1=state[1]==1?0:k1;
            newT[2]=state[2]==1?boiling:
              (b[2]+k0*b[0]/d[0]+k1*b[1]/d[1])/(d[2]-k0*a0/d[0]-k1*a1/d[1]);
            newT[0]=(b[0]+a0*newT[2])/d[0];newT[1]=(b[1]+a1*newT[2])/d[1];
            bool changed=false;
            double neigh[3]={k0*newT[2], k1*newT[2], k0*newT[0]+k1*newT[1]};
            for(int j=0;j<3;j++){
                if(w[j]<=0.)continue;
                double excess=rhs[j]+neigh[j]-diag[j]*boiling;
                int active=excess<=0?0:(excess>=w[j]*L?2:1);
                ev[j]=std::clamp(excess/L,0.,w[j]);
                if(state[j]!=active){changed=true;state[j]=active;}
            }
            if(!changed)break;
        }
        for(int j=0;j<3;j++){
            int id=i+j*n;
            energy[id]=dt*(source[id]-h[id]*newT[j]);
            t[id]=newT[j]; water[id]-=ev[j];vap[id]=ev[j];
        }
    }
    return 0;
}
