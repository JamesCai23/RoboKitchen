// CPython public sequence, attribute, dictionary and typed-buffer APIs only.
// SDK vectors are borrowed during this callback, never read after return.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <new>
#include <vector>
namespace {
struct Failure {};
void ensure(bool ok) {
    if(!ok){if(!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError,"646 invalid contact input"); throw Failure{};}
}
struct Obj {
    PyObject *p;
    explicit Obj(PyObject *v):p(v){ensure(v);}
    Obj(const Obj&)=delete;
    ~Obj(){Py_XDECREF(p);}
    operator PyObject*()const{return p;}
    PyObject *release(){PyObject *q=p;p=nullptr;return q;}
};
PyObject* item(PyObject* x,int n){PyObject* v=PyTuple_GetItem(x,n);ensure(v);return v;}
long integer(PyObject*x){long v=PyLong_AsLong(x);ensure(!PyErr_Occurred());return v;}
double number(PyObject*x){double v=PyFloat_AsDouble(x);ensure(!PyErr_Occurred());return v;}
struct Field {
    Obj name;
    explicit Field(const char* s):name(PyUnicode_FromString(s)){}
    PyObject *get(PyObject*x){return PyObject_GetAttr(x,name);}
    long index(PyObject*x){Obj q(get(x));return integer(q);}
    double value(PyObject*x){Obj q(get(x));return number(q);}
};
struct Vector {
    Field X{"x"},Y{"y"},Z{"z"},state{"__getstate__"};
    PyObject *packed;
    void xyz(PyObject* v,double *f){
        if((PyObject*)Py_TYPE(v)==packed){
            Obj q(PyObject_CallMethodNoArgs(v,state.name));
            ensure(PyTuple_Check(q.p)&&PyTuple_Size(q)==3);
            for(int i=0;i<3;i++)f[i]=number(item(q,i));
        }else{f[0]=X.value(v);f[1]=Y.value(v);f[2]=Z.value(v);}
    }
};
struct Hit { double v[12]; };
PyObject *collect(PyObject*,PyObject*args)try{
    PyObject *headers,*data,*pairs,*resolve,*hits,*touch,*packed;
    int pending,collider;
    if(!PyArg_ParseTuple(args,"OOOOOOOpp",&headers,&data,&pairs,&resolve,&hits,&touch,&packed,&pending,&collider))return nullptr;
    Field size("num_contact_data"),offs("contact_data_offset"),actor0("actor0"),actor1("actor1");
    Field body0("collider0"),body1("collider1");
    Field impulse("impulse"),point("position"),norm("normal");
    Vector vec;vec.packed=packed;
    Obj iter(PyObject_GetIter(headers));
    std::vector<Hit> result;
    result.reserve(224);
    Py_ssize_t available=PyObject_Length(data);
    ensure(available>=0);
    Obj points(PyObject_GetIter(data));
    Py_ssize_t cursor=0;
    while(PyObject *next=PyIter_Next(iter)){
        Obj row(next);
        long n=size.index(row);if(!n)continue;
        const long start=offs.index(row);
        ensure(start>=0 && n>0 && n<=available-start);
        Obj i(actor0.get(row)),j(actor1.get(row)),ca(collider?body0.get(row):Py_NewRef(Py_None)),cb(collider?body1.get(row):Py_NewRef(Py_None)),
            key(collider?PyTuple_Pack(4,i.p,j.p,ca.p,cb.p):PyTuple_Pack(2,i.p,j.p));
        PyObject *p=PyDict_GetItemWithError(pairs,key);
        if(!p){
            ensure(!PyErr_Occurred());
            Obj found(PyObject_CallFunctionObjArgs(resolve,i.p,j.p,ca.p,cb.p,nullptr));
            p=PyDict_GetItemWithError(pairs,key);ensure(p);
        }
        PyObject* pair=item(p,0);
        bool record=hits!=Py_None && pair!=Py_None;
        if(hits!=Py_None && item(p,1)!=Py_None)
            ensure(PySet_Add(touch,item(p,1))==0);
        const bool food=pending && item(p,5)==Py_True;
        if(!record && !food) continue;
        const double sign=number(item(p,4));
        PyObject* old=record?PyDict_GetItemWithError(hits,pair):nullptr;
        ensure(!PyErr_Occurred());
        double total=old?number(item(old,0)):0.;
        PyObject* where=old?item(old,1):Py_None;
        double last[3]={};
        bool replace=false;
        for(long k=start;k<start+n;++k) {
            // Iterator is quicker than the overloaded vector subscript.
            // Never assume SDK header ranges are contiguous or in order.
            Obj c(k==cursor?PyIter_Next(points):PySequence_GetItem(data,k));
            if(k==cursor)++cursor;
            Obj raw(impulse.get(c));
            double f[3],xyz[3];
            vec.xyz(raw,f);
            const bool used=food && (f[0]||f[1]||f[2]);
            bool changed=false;
            if(record){
                const double g=std::sqrt(f[0]*f[0]+f[1]*f[1]+f[2]*f[2]);
                changed=g>total || (!replace && where==Py_None);
                total+=g;
            }
            if(used || changed){
                Obj q(point.get(c));vec.xyz(q,xyz);
                if(changed){std::copy_n(xyz,3,last);replace=true;}
                if(used) {
                    double a[3]={};if(collider){Obj normal(norm.get(c));vec.xyz(normal,a);}
                    Hit dest;
                    dest.v[0]=integer(item(p,6));dest.v[1]=integer(item(p,7));dest.v[2]=integer(item(p,8));
                    for(int m=0;m<3;++m){
                        dest.v[m+3]=f[m]*sign;dest.v[m+6]=xyz[m];dest.v[m+9]=a[m]*sign;
                    }
                    result.push_back(dest);
                }
            }
        }
        if(record){
            Obj loc(replace?Py_BuildValue("(ddd)",last[0],last[1],last[2]):Py_NewRef(where));
            Obj value(Py_BuildValue("(dO)",total,loc.p));
            ensure(PyDict_SetItem(hits,pair,value)==0);
        }
    }
    ensure(!PyErr_Occurred());
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(Hit));
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}

struct Buffer{
    Py_buffer v{};
    Buffer(PyObject*x,bool write=false){
        ensure(PyObject_GetBuffer(x,&v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT|(write?PyBUF_WRITABLE:0))==0);
    }
    ~Buffer(){PyBuffer_Release(&v);}
    double* data(Py_ssize_t size)const{
        ensure(v.len==size*8 && v.itemsize==8 && v.format && !std::strcmp(v.format,"d"));
        return static_cast<double*>(v.buf);
    }
};
// World-space point velocities from the same sampled previous-step motion.
// Fill the last three columns of task-owned rows. The SDK data stays immutable.
PyObject* slip(PyObject*, PyObject* args)try{
    PyObject *records,*x,*v,*w;
    if(!PyArg_ParseTuple(args,"OOOO",&records,&x,&v,&w))return nullptr;
    Buffer B(records,true),X(x),V(v),W(w);
    ensure(B.v.len%(12*8)==0 && X.v.len%(3*8)==0);
    const Py_ssize_t n=X.v.len/24;
    auto* p=X.data(n*3);auto* vel=V.data(n*3);auto* spin=W.data(n*3);
    double *row=B.data(B.v.len/8);
    for(Py_ssize_t i=0;i<B.v.len/(12*8);++i,row+=12) {
        double ab[2][3]={};
        for(int h=0;h<2;++h) {
            auto k=static_cast<Py_ssize_t>(row[h+1]);
            if(k==-1)continue;
            ensure(k>=0 && k<n);
            auto *r=p+k*3;auto *u=vel+k*3;auto *s=spin+k*3;
            const double a=row[6]-r[0],b=row[7]-r[1],c=row[8]-r[2];
            ab[h][0]=u[0]+(s[1]*c-s[2]*b);
            ab[h][1]=u[1]+(s[2]*a-s[0]*c);
            ab[h][2]=u[2]+(s[0]*b-s[1]*a);
        }
        for(int h=0;h<3;++h)row[9+h]=ab[1][h]-ab[0][h];
    }
    Py_RETURN_NONE;
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}

// Typed arrays below belong to Python. Do not access SDK storage directly.
void add(PyObject* dict,PyObject* k,double increment){
    PyObject *prev=PyDict_GetItemWithError(dict,k);
    ensure(!PyErr_Occurred());
    Obj val(PyFloat_FromDouble((prev?number(prev):0.)+increment));
    ensure(PyDict_SetItem(dict,k,val)==0);
}
PyObject* pocket(PyObject*, PyObject* args)try{
    PyObject *samples,*rules,*forces,*vertical,*extra;
    double assist,rattle,period;
    if(!PyArg_ParseTuple(args,"OOOOOddd",&samples,&rules,&forces,&vertical,&extra,&assist,&rattle,&period))return nullptr;
    Buffer B(samples);
    ensure(B.v.len%(12*8)==0 && period>0);
    const double *row=B.data(B.v.len/8);
    for(int i=0;i<B.v.len/(12*8);i++,row+=12){
        const double mag=row[1];
        if(!mag)continue;
        PyObject* route=PyList_GetItem(rules,static_cast<int>(row[0]));ensure(route);
        const double speed=std::max(0.,row[2]/mag),f=mag/period,fz=row[5]/period;
        add(forces,item(route,0),f);add(forces,item(route,1),f);
        add(vertical,item(route,0),std::max(0.,fz));add(vertical,item(route,1),std::max(0.,-fz));
        const long num=integer(item(route,4));if(num)assist+=mag/.05;if(num==2)assist+=mag/.05;
        if(item(route,5)==Py_True && speed>.001)rattle+=mag;
        if(item(route,6)!=Py_None || (speed>.005 && mag*speed>1.e-8)){
            Obj ix(PyLong_FromLong(i));ensure(PyList_Append(extra,ix)==0);
        }
    }
    return Py_BuildValue("(dd)",assist,rattle);
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}

// Process every projected positive impulse in order, including repeated points.
// Newly contacting pairs, robot, tools and drain actuation always return to the
// unmodified material and sound calculations. Static lab forces remain measured.
PyObject* cake(PyObject*, PyObject* args)try{
    PyObject *samples,*rules,*support,*up,*lab,*active,*history,*extra;
    double dt;
    if(!PyArg_ParseTuple(args,"OOOOOOOOd",&samples,&rules,&support,&up,&lab,&active,&history,&extra,&dt))return nullptr;
    Buffer B(samples);
    ensure(B.v.len%(12*8)==0 && dt>0);
    const double *row=B.data(B.v.len/8);
    int num=0;
    for(int i=0;i<B.v.len/(12*8);i++,row+=12){
        const double j=row[1];if(j<=1.e-10)continue;
        num++;
        PyObject* route=PyList_GetItem(rules,static_cast<int>(row[0]));ensure(route);
        PyObject *uv=item(route,5),*vu=item(route,6),*role=item(route,4);
        if(std::abs(row[11])>.5 && row[5]*row[11]>0.){
            const bool upper=row[11]>0.;
            if(item(route,upper?7:8)==Py_True){
                PyObject *key=upper?uv:vu;
                add(support,key,std::abs(row[5])/dt);add(up,key,std::abs(row[5]));
            }
        }
        ensure(PySet_Add(active,uv)==0);
        add(lab,item(role,0),j);
        int old1=PySequence_Contains(history,uv),old2=PySequence_Contains(history,vu);
        ensure(old1>=0 && old2>=0);
        if(item(role,2)==Py_True || item(role,3)==Py_True || (!old1 && !old2)){
            Obj ix(PyLong_FromLong(i));ensure(PyList_Append(extra,ix)==0);
        }
    }
    return PyLong_FromLong(num);
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}

PyMethodDef methods[]={
    {"collect",collect,METH_VARARGS,nullptr},{"slip",slip,METH_VARARGS,nullptr},{"pocket",pocket,METH_VARARGS,nullptr},{"cake",cake,METH_VARARGS,nullptr},
    {nullptr,nullptr,0,nullptr}
};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_points646",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__points646(){return PyModule_Create(&module);}
