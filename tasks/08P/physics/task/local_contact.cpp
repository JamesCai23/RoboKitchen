// SI, double precision. Same sampled blade and same triangular interfaces.
// Compute the nearest surface and pressure moments in one traversal.
#include <algorithm>
#include <cmath>
#include <limits>
extern "C" void flank(int n,const double *face,const double *sweep,int sign,
                       double span,double rail,double width,double bevel,double *out){
    const double slope=width/(2*bevel);
    double gap=std::numeric_limits<double>::infinity(), load=0, low=0;
    double moment[3]={};int nearest=-1;
    for(int j=0;j<n;j++){
        const double* a=face+3*j;
        const double z=a[2];
        if(z<0 || z>rail)continue;
        double g=sign*a[0]-std::min(slope*z,width/2);
        if(std::abs(a[1])<=span && g<gap){gap=g;nearest=j;}
        if(sweep && sweep[j]>=0 && z>0 && z<rail){
            double r=std::max(0.,std::min(width/2,z*width/(2*bevel))-sign*a[0]);
            load+=r;
            if(z<bevel)low+=r;
            for(int d=0;d<3;d++)moment[d]+=r*a[d];
        }
    }
    out[0]=nearest;out[1]=gap;out[2]=load;
    if(load>0){
        out[3]=slope*low/load;
        for(int d=0;d<3;d++)out[4+d]=moment[d]/load;
    }
}
// Intersect every longitudinal, ring and diagonal edge with x exactly as
// in the sampled tissue guard. Select the highest point in the blade span.
extern "C" int edge_inside(int n,int ring,const double *p,double x,double span,double *out){
    double peak=0.;
    for(int kind=0;kind<3;kind++){
        const int last=kind==1?n:n-ring;
        for(int k=0;k<last;k++){
            int j=kind==0?k+ring:k-k%ring+(k+1)%ring+(kind==2?ring:0);
            const double *a=p+3*k,*b=p+3*j;
            double d=b[0]-a[0];
            if((a[0]-x)*(b[0]-x)>0 || std::abs(d)<=1.e-12)continue;
            double u=(x-a[0])/d;
            double y=a[1]+u*(b[1]-a[1]),z=a[2]+u*(b[2]-a[2]);
            if(std::abs(y)<span && z>peak){
                out[0]=x;out[1]=y;out[2]=z;peak=z;
            }
        }
    }
    return peak>0;
}

// A triangle cut by the signed material plane is either all covered, or its
// covered part or complement is a similar triangle at the isolated vertex.
extern "C" double covered(int n,const int* f,const double* v,const double* weight) {
    double total=0;
    for(int j=0;j<n;++j,f+=3) {
        const double a=v[f[0]],b=v[f[1]],c=v[f[2]];
        const int count=(a>=0)+(b>=0)+(c>=0);
        if(!count) continue;
        if(count==3){total+=weight[j]; continue;}
        const bool positive=(count==1);
        double x=a,y=b,z=c;
        if((a>=0)!=positive){
            x=(b>=0)==positive?b:c;
            y=a;
            z=(b>=0)==positive?c:b;
        }
        const double frac=x/(x-y)*(x/(x-z));
        total+=weight[j]*(positive?frac:1.-frac);
    }
    return total;
}

#include <unordered_map>
extern "C" void clip_faces(int n,const int* f,int npts,const double* score,int* triangles,int* edges,int *sizes) {
    int count=0,ne=0;
    std::unordered_map<int,int> hits;
    hits.reserve(250);
    for(int j=0;j<n;++j){
        auto t=f+3*j;
        if(score[t[0]]>=0 && score[t[1]]>=0 && score[t[2]]>=0){
            std::copy(t,t+3,triangles+3*count++);
        }
    }
    for(int j=0;j<n;++j){
        auto t=f+3*j;
        int npos=(score[t[0]]>=0)+(score[t[1]]>=0)+(score[t[2]]>=0);
        if(npos==0||npos==3)continue;
        int polygon[4];int m=0;
        for(int k=0;k<3;++k){
            int a=t[k],b=t[(k+1)%3];
            if(score[a]>=0)polygon[m++]=a;
            if((score[a]>=0)==(score[b]>=0))continue;
            auto lo=std::min(a,b),hi=std::max(a,b);
            auto inserted=hits.emplace(lo*npts+hi,npts+ne);
            if(inserted.second){
                edges[2*ne]=lo;edges[2*ne+1]=hi;++ne;
            }
            polygon[m++]=inserted.first->second;
        }
        std::copy(polygon,polygon+3,triangles+3*count++);
        if(m==4){
            int *out=triangles+3*count++;
            out[0]=polygon[0];out[1]=polygon[2];out[2]=polygon[3];
        }
    }
    sizes[0]=count;sizes[1]=ne;
}
