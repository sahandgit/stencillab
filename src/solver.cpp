#include <algorithm>
#include <cmath>
#include <vector>
#include <omp.h>

// Unit square, n*n interior unknowns, zero Dirichlet boundaries.
// Face arrays x[n][n+1], y[n+1][n] contain h^-2*k(face).
static void apply(int n, const double* fx,const double* fy,const double* u,double* v) {
  #pragma omp parallel for schedule(static)
  for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
    int k=j*n+i,x=j*(n+1)+i,y=k;
    double a=fx[x],b=fx[x+1],c=fy[y],d=fy[y+n];
    v[k]=(a+b+c+d)*u[k];
    if(i>0) v[k]-=a*u[k-1];
    if(i<n-1) v[k]-=b*u[k+1];
    if(j>0) v[k]-=c*u[k-n];
    if(j<n-1) v[k]-=d*u[k+n];
  }
}
static double dot(int m,const double*a,const double*b) {
  double s=0;
  #pragma omp parallel for reduction(+:s) schedule(static)
  for(int i=0;i<m;++i) s+=a[i]*b[i];
  return s;
}
extern "C" void stencil_apply(int n,const double*fx,const double*fy,const double*u,double*v,int threads) {
  omp_set_num_threads(threads); apply(n,fx,fy,u,v);
}
extern "C" int stencil_solve(int n,const double*fx,const double*fy,const double*b,double*x,double tol,int maxit,int threads,int jacobi,int replace,double*history) {
  omp_set_num_threads(threads);
  omp_set_dynamic(0);
  int m=n*n;
  std::vector<double> r(m),p(m),z(m),q(m),inv(m);
  #pragma omp parallel for schedule(static)
  for(int k=0;k<m;++k) {
    int j=k/n,i=k%n,s=j*(n+1)+i;
    x[k]=0; r[k]=b[k];
    inv[k]=jacobi?1/(fx[s]+fx[s+1]+fy[k]+fy[k+n]):1;
    z[k]=inv[k]*r[k]; p[k]=z[k];
  }
  double bn=std::sqrt(dot(m,b,b)), rho=dot(m,r.data(),z.data());
  history[0]=bn;
  if (bn==0) return 0;
  for(int it=1;it<=maxit;++it) {
    apply(n,fx,fy,p.data(),q.data());
    double den=dot(m,p.data(),q.data());
    if(!(den>0) || !std::isfinite(den)) return -2;
    double alpha=rho/den;
    #pragma omp parallel for schedule(static)
    for(int k=0;k<m;++k) {x[k]+=alpha*p[k];r[k]-=alpha*q[k];}
    double rn=std::sqrt(dot(m,r.data(),r.data()));
    bool restart=(rn<=tol*bn)||(replace>0 && it%replace==0);
    if(restart) {
      apply(n,fx,fy,x,q.data());
      #pragma omp parallel for schedule(static)
      for(int k=0;k<m;++k) r[k]=b[k]-q[k];
      rn=std::sqrt(dot(m,r.data(),r.data()));
    }
    history[it]=rn;
    if(rn<=tol*bn) return it;
    #pragma omp parallel for schedule(static)
    for(int k=0;k<m;++k) z[k]=inv[k]*r[k];
    double fresh=dot(m,r.data(),z.data()),beta=restart?0:fresh/rho;
    #pragma omp parallel for schedule(static)
    for(int k=0;k<m;++k) p[k]=z[k]+beta*p[k];
    rho=fresh;
  }
  return -1;
}
