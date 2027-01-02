// CPU depth + instance registration. No Kit pointers and no fast-math.
// Codes index the current control's surface readings, never a previous image.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;

static double film_at(int k, double d, const double *v, const double *skin, int nr, int na) {
    const auto mat=v, pos=v+16, rot=v+19;
    const double radius=v[28],bulk=v[29],bottom=v[30];
    double ray[3]={((4*(k%288)+2.5-576.)/960.)*d,((324.-4*(k/288)-2.5)/960.)*d,-d};
    double world[3],local[3];
    for(int j=0;j<3;j++)
        world[j]=ray[0]*mat[j]+ray[1]*mat[4+j]+ray[2]*mat[8+j]+mat[12+j]-pos[j];
    for(int j=0;j<3;j++)
        local[j]=world[0]*rot[j]+world[1]*rot[3+j]+world[2]*rot[6+j];
    if(local[2]<bottom)return bulk;
    const double x=local[0],y=local[1];
    double ri=clamp((x*x+y*y)/(radius*radius)*nr-.5,0.,nr-1.00001);
    double aj=atan2(y,x)*(na/(2*M_PI))-.5;
    int i=int(ri),j=int(floor(aj));
    double u=ri-i,w=aj-j;
    int l=(j+na)%na,r=(j+1+na)%na;
    auto row=[&](int a){return (1.-w)*skin[a*na+l]+w*skin[a*na+r];};
    return row(i)*(1.-u)+row(i+1)*u;
}

extern "C" int register_ck(int size,int ncode,const int32_t *code,const double *temps,
    const uint32_t *ids,const float *depth,const double *pose,const double *skin,
    int nr,int na,uint16_t *out,int32_t *count,double *stats){
    int known=0;
    for(int k=0;k<288*162;k++){
        uint32_t id=ids[k];
        if(id>=uint32_t(size) || !(depth[k]>0) || !isfinite(depth[k]))continue;
        int a=code[id];
        if(a<0)continue;
        if(a>=ncode)return -1;
        double t=temps[a];
        if(a==0 && nr){
            t=film_at(k,depth[k],pose,skin,nr,na);
            double *p=stats+3*id;
            p[0]+=t;
            p[1]=count[id]?min(p[1],t):t;
            p[2]=count[id]?max(p[2],t):t;
        }
        if(!isfinite(t))return -1;
        out[k]=uint16_t(clamp(nearbyint((t+273.15)*100.),1.,65535.));
        ++count[id];
        ++known;
    }
    return known;
}
