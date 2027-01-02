#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

struct HydroState {
    int cuts,samples,columns,steel,bowl_bins;
    double column_area,column_height,steel_width,pot_area,cosine,lip_z;
    const double *pose,*rotation,*samples_xyz,*cut_volume,*crest,*liquid,*floor,*rim;
    const double *steel_xyz,*steel_ml,*bowl_height,*bowl_volume;
    const int64_t *zone;
    double *wet,*levels,*food_ml,*centre,*tool;
};

using Vec=std::array<double,3>;
static double unit(double x) {return std::clamp(x,0.,1.);}
static Vec apply(const double *r,const double *x,const double *t) {
    return {t[0]+r[0]*x[0]+r[1]*x[1]+r[2]*x[2],
            t[1]+r[3]*x[0]+r[4]*x[1]+r[5]*x[2],
            t[2]+r[6]*x[0]+r[7]*x[1]+r[8]*x[2]};
}
static bool inside_pot(const Vec &p,const double *pot,const double *r,double bottom) {
    double x=p[0]-pot[0],y=p[1]-pot[1],z=p[2]-pot[2];
    double a=x*r[0]+y*r[3]+z*r[6],b=x*r[1]+y*r[4]+z*r[7];
    return a*a+b*b<.182*.182 && x*r[2]+y*r[5]+z*r[8]>bottom;
}
static double ceramic_height(const HydroState &s,double amount) {
    const double *v=s.bowl_volume,*h=s.bowl_height;
    if (amount<=v[0]) return h[0];
    if (amount>=v[s.bowl_bins-1]) return h[s.bowl_bins-1];
    int i=int(std::upper_bound(v,v+s.bowl_bins,amount)-v)-1;
    return h[i]+(h[i+1]-h[i])*(amount-v[i])/(v[i+1]-v[i]);
}

// Resolve a substantially level pot with the same three coupled waterline
// iterations as the general tilted-vessel implementation.
extern "C" void horizontal_hydro(HydroState *state) {
    HydroState &s=*state;
    const double *pot=s.pose+7,*pot_rot=s.rotation+9;
    const bool near=std::hypot(s.pose[0]-pot[0],s.pose[1]-pot[1])<.235;
    std::vector<double> sorted(s.columns),accum(s.columns),knots(s.columns);
    struct Column {Vec mid;double bottom,span;bool covered;};
    std::vector<Column> columns;
    std::vector<Vec> steel;
    std::vector<double> steel_weight;
    if (near) {
        columns.resize(s.columns);steel.reserve(s.steel);steel_weight.reserve(s.steel);
        for (int j=0;j<s.steel;++j) {
            Vec p=apply(s.rotation,s.steel_xyz+3*j,s.pose);
            if (inside_pot(p,pot,pot_rot,.010)) {steel.push_back(p);steel_weight.push_back(s.steel_ml[j]);}
        }
    }
    for (int j=0;j<s.columns;++j) {
        const double *a=s.floor+3*j,*b=s.rim+3*j;
        sorted[j]=a[2];
        if (near) {
            Vec mid={(a[0]+b[0])*.5,(a[1]+b[1])*.5,(a[2]+b[2])*.5};
            columns[j]={mid,std::min(a[2],b[2]),std::max(1e-6,std::abs(a[2]-b[2])),inside_pot(mid,pot,pot_rot,0.)};
        }
    }
    std::sort(sorted.begin(),sorted.end());double total=0.;
    for (int j=0;j<s.columns;++j) {
        total+=sorted[j];accum[j]=total;
        knots[j]=(sorted[j]*(j+1)-total)*(s.column_area/s.cosine);
    }
    std::vector<double> sample_z(s.cuts*s.samples);
    for (int j=0;j<s.cuts;++j) {
        const double *r=s.rotation+(j+3)*9+6;
        for (int n=0;n<s.samples;++n) {
            int k=j*s.samples+n;const double *p=s.samples_xyz+3*k;
            sample_z[k]=s.pose[(j+3)*7+2]+r[0]*p[0]+r[1]*p[1]+r[2]*p[2];
        }
    }
    std::fill(s.tool,s.tool+5,0.);std::copy(s.pose,s.pose+3,s.tool+2);
    for (int iter=0;iter<3;++iter) {
        std::fill(s.food_ml,s.food_ml+5,0.);
        for (int j=0;j<s.cuts;++j) if (s.zone[j]>=0) s.food_ml[s.zone[j]]+=1e6*s.cut_volume[j]*s.wet[j];
        s.levels[0]=pot[2]+.010+(s.liquid[0]+s.food_ml[0]+s.tool[0])*1e-6/s.pot_area;
        if (near) {
            double displaced=0.,wet=0.;Vec first={};
            for (const auto &c:columns) {
                double f=c.covered?unit((s.levels[0]-c.bottom)/c.span):0.;
                double ml=f*s.column_height*s.column_area;
                wet+=f;displaced+=ml;
                if (iter==2) {first[0]+=ml*c.mid[0];first[1]+=ml*c.mid[1];first[2]+=ml*(c.bottom+.5*f*c.span);}
            }
            for (size_t j=0;j<steel.size();++j) {
                const Vec &p=steel[j];double ml=steel_weight[j]*unit(.5+(s.levels[0]-p[2])/s.steel_width);
                displaced+=ml;if (iter==2) for (int d=0;d<3;++d) first[d]+=ml*p[d];
            }
            s.tool[0]=displaced;s.tool[1]=wet/s.columns;
            if (iter==2 && displaced>1e-7) for (int d=0;d<3;++d) s.tool[2+d]=first[d]/displaced;
        }
        double amount=s.liquid[1]+s.food_ml[1];
        int i=std::clamp(int(std::upper_bound(knots.begin(),knots.end(),amount)-knots.begin())-1,0,s.columns-1);
        s.levels[1]=std::min(s.lip_z,(amount*s.cosine/s.column_area+accum[i])/(i+1));
        for (int b=0;b<3;++b) s.levels[b+2]=s.pose[(27+b)*7+2]+ceramic_height(s,s.liquid[b+2]+s.food_ml[b+2]);
        for (int j=0;j<s.cuts;++j) {
            int zone=s.zone[j];double sum=0.;Vec local={};
            if (zone>=0 && s.liquid[zone]>.0001) {
                double level=s.levels[zone]+s.crest[j];
                for (int n=0;n<s.samples;++n) {
                    int k=j*s.samples+n;double w=unit(.5+(level-sample_z[k])/.0028);sum+=w;
                    if (iter==2) for (int d=0;d<3;++d) local[d]+=w*s.samples_xyz[3*k+d];
                }
            }
            s.wet[j]=sum/s.samples;
            if (iter==2) {
                for (double &x:local) x/=std::max(sum,1e-10);
                Vec world=apply(s.rotation+(j+3)*9,local.data(),s.pose+(j+3)*7);
                std::copy(world.begin(),world.end(),s.centre+3*j);
            }
        }
    }
}
