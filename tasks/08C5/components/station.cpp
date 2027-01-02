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
struct Array {
    Py_buffer p{};
    explicit Array(PyObject *x, bool enabled) {
        if(enabled)ensure(PyObject_GetBuffer(x,&p,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)==0);
    }
    ~Array(){if(p.obj)PyBuffer_Release(&p);}
    template <class T>
    const T* get(bool use,Py_ssize_t count=0) {
        if(!use)return nullptr;
        ensure(p.itemsize==sizeof(T) && p.len>=count*Py_ssize_t(sizeof(T)));
        return static_cast<const T*>(p.buf);
    }
};
struct Span {long first,count,group;PyObject *record;};
static void ordered(bool same){
    if(!same){PyErr_SetString(PyExc_ArithmeticError,"native contact view differed from SDK");throw Failure{};}
}
struct Hit { double v[12]; };
PyObject *collect(PyObject*,PyObject*args)try{
    PyObject *headers,*data,*pairs,*resolve,*hits,*touch,*packed;
    int pending,sep,check;
    PyObject *view;
    const bool collider=true;
    PyObject* metadata;
    Field separation("separation");
    if(!PyArg_ParseTuple(args,"OOOOOOOOppOp",&headers,&data,&pairs,&resolve,&hits,&touch,&packed,&metadata,&pending,&sep,&view,&check))return nullptr;
    Field size("num_contact_data"),offs("contact_data_offset"),actor0("actor0"),actor1("actor1");
    Field body0("collider0"),body1("collider1");
    Field impulse("impulse"),point("position"),norm("normal");
    Vector vec;vec.packed=packed;
    Obj iter(PyObject_GetIter(headers));
    std::vector<Hit> result;
    result.reserve(224);
    Py_ssize_t available=PyObject_Length(data);
    ensure(available>=0);
    const bool bulk=view!=Py_None;
    auto field=[&](int i){return bulk?item(view,i):Py_None;};
    Array f(field(1),bulk),x(field(2),bulk),nrm(field(3),bulk),gap(field(4),bulk),cnt(field(5),bulk),off(field(6),bulk);
    auto *keys=field(0);
    Py_ssize_t cap=f.p.len/sizeof(float), groups=cnt.p.len/sizeof(uint32_t);
    auto *strength=f.get<float>(bulk);
    auto *positions=x.get<float>(bulk,3*cap);
    auto *normals=nrm.get<float>(bulk,3*cap);
    auto *distances=gap.get<float>(bulk,cap);
    auto *counts=cnt.get<uint32_t>(bulk);
    auto *starts=off.get<uint32_t>(bulk,groups);
    std::vector<long> used(groups,0);
    std::vector<Span> spans;
    spans.reserve(128);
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
        long group=-1;
        if(bulk){
            Obj actorKey(PyTuple_Pack(2,i.p,j.p));
            PyObject *groupObject=PyDict_GetItemWithError(keys,actorKey);
            if(groupObject){
                group=integer(groupObject);
                ensure(group>=0 && group<groups);
                used[group]+=n;
            }else ensure(!PyErr_Occurred());
        }
        spans.push_back({start,n,group,p});
    }
    ensure(!PyErr_Occurred());
    for(long k=0;k<groups;k++){
        if(!used[k])continue;
        if(used[k]!=counts[k] || starts[k]>cap-used[k])used[k]=-1;
        else used[k]=starts[k];
    }
    for(auto &span:spans){
        const auto start=span.first,n=span.count,g=span.group;
        const auto base=g<0?-1:used[g];
        if(base>=0)used[g]+=n;
        PyObject *p=span.record;
        PyObject* pair=item(p,0);
        bool record=hits!=Py_None && pair!=Py_None;
        if(hits!=Py_None && item(p,1)!=Py_None)
            ensure(PySet_Add(touch,item(p,1))==0);
        const bool food=pending && item(p,2)!=Py_None;
        if(!record && !food) continue;

        PyObject* old=record?PyDict_GetItemWithError(hits,pair):nullptr;
        ensure(!PyErr_Occurred());
        double total=old?number(item(old,0)):0.;
        PyObject* where=old?item(old,1):Py_None;
        double last[3]={};
        bool replace=false;
        for(long k=start;k<start+n;++k) {
            const long slot=base<0?-1:base+k-start;
            if(slot>=0 && !check && !strength[slot]){
                // Keep the first hit even if its impulse is exactly zero.
                if(record && !replace && where==Py_None){
                    std::copy_n(positions+slot*3,3,last);
                    replace=true;
                }
                continue;
            }
            // Iterator is quicker than the overloaded vector subscript.
            // Never assume SDK header ranges are contiguous or in order.
            Obj c(k==cursor?PyIter_Next(points):PySequence_GetItem(data,k));
            if(k==cursor)++cursor;
            Obj raw(impulse.get(c));
            double f[3],xyz[3];
            vec.xyz(raw,f);
            const bool nonzero=f[0]||f[1]||f[2];
            if(slot>=0){
                ordered(nonzero==(strength[slot]!=0));
                if(nonzero){
                    const double d=std::sqrt(f[0]*f[0]+f[1]*f[1]+f[2]*f[2]);
                    const double projected=f[0]*normals[slot*3]+f[1]*normals[slot*3+1]+f[2]*normals[slot*3+2];
                    ordered(std::abs(d-std::abs(strength[slot]))<=d*2.e-6 &&
                            std::abs(projected-d)<=d*2.e-6);
                }
            }
            const bool used=food && nonzero;
            bool changed=false;
            if(record){
                const double g=std::sqrt(f[0]*f[0]+f[1]*f[1]+f[2]*f[2]);
                changed=g>total || (!replace && where==Py_None);
                total+=g;
            }
            if(used || changed){
                if(slot>=0 && !check)std::copy_n(positions+3*slot,3,xyz);
                else {
                    Obj q(point.get(c));vec.xyz(q,xyz);
                    if(slot>=0)for(int m=0;m<3;m++)ordered(positions[3*slot+m]==xyz[m]);
                }
                if(changed){std::copy_n(xyz,3,last);replace=true;}
                if(used) {
                    double a[3];
                    if(slot>=0 && !check)std::copy_n(normals+3*slot,3,a);
                    else {
                        Obj normal(norm.get(c));vec.xyz(normal,a);
                        if(slot>=0)for(int m=0;m<3;m++)ordered(normals[3*slot+m]==a[m]);
                    }
                    Hit dest;
                    for (int m=0;m<3;++m) {
                        dest.v[m]=xyz[m]; dest.v[m+3]=a[m]; dest.v[m+6]=f[m];
                    }
                    dest.v[9]=sep?(slot>=0&&!check?distances[slot]:separation.value(c)):0.;
                    if(slot>=0 && check && sep)ordered(dest.v[9]==distances[slot]);
                    dest.v[10]=integer(item(p,3)); dest.v[11]=integer(item(p,4));
                    ensure(PyList_Append(metadata,item(p,2))==0);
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
    return PyByteArray_FromStringAndSize(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(Hit));
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}

PyMethodDef methods[]={{"collect",collect,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_station646",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__station646(){return PyModule_Create(&module);}
