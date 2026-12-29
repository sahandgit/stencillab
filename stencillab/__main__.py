"""Reproducible manufactured solutions, CSR comparisons and native profiling."""
import argparse, json, os, platform, time
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import cg
from . import faces, apply, solve, assemble, manufactured

def timed(f, repeats):
    measurements=[]; result=f()  # warm up outside timing
    for _ in range(repeats):
        start=time.perf_counter()
        result=f()
        measurements.append(time.perf_counter()-start)
    return result,float(np.median(measurements)),measurements

def run(out,sizes,threads,repeats):
    data={"environment":{"platform":platform.platform(),"python":platform.python_version(),
          "numpy":np.__version__,"scipy":scipy.__version__,"visible_cpus":os.cpu_count(),
          "affinity_cpus":len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
          "openblas_threads":os.getenv("OPENBLAS_NUM_THREADS"),
          "timings":"Median of warm runs; includes Python/native call and native allocations; excludes face construction and CSR setup."},
          "convergence":[],"profiling":[],"preconditioning":[]}
    for n in (15,31,63,127):
        u,b=manufactured(n); x,h=solve(*faces(n),b)
        data["convergence"].append({"n":n,"h":1/(n+1),"relative_l2_error":float(np.linalg.norm(x-u)/np.linalg.norm(u))})
    for n in sizes:
        f=faces(n,10); a=assemble(*f)
        b=np.random.default_rng(42).normal(size=n*n); bn=np.linalg.norm(b)
        M=diags(1/a.diagonal())
        def csr():
            it=[0]
            def count(_): it[0]+=1
            x,status=cg(a,b,M=M,rtol=1e-8,atol=0,callback=count,maxiter=10000)
            if status!=0: raise RuntimeError(f"CSR CG failed {status}")
            return x,it[0]
        (ref,its),t,samples=timed(csr,repeats)
        data["profiling"].append({"n":n,"backend":"SciPy CSR","threads":1,"seconds":t,"samples":samples,"iterations":its,"relative_residual":float(np.linalg.norm(a@ref-b)/bn),"relative_solution_error":0.0})
        for nt in threads:
            (x,h),t,samples=timed(lambda:solve(*f,b,rtol=1e-8,threads=nt),repeats)
            res=float(np.linalg.norm(a@x-b)/bn)
            if res>1.01e-8: raise RuntimeError(f"residual gate {res}")
            data["profiling"].append({"n":n,"backend":"C++ OpenMP matrix-free","threads":nt,"seconds":t,"samples":samples,"iterations":len(h)-1,"relative_residual":res,
            "relative_solution_error":float(np.linalg.norm(x-ref)/np.linalg.norm(ref))})
    n=48
    for contrast in (1,10,100,1000):
        f=faces(n,contrast); a=assemble(*f); b=np.ones(n*n)
        for preconditioned in (False,True):
            x,h=solve(*f,b,rtol=1e-8,jacobi=preconditioned)
            data["preconditioning"].append({"contrast":contrast,"jacobi":preconditioned,"iterations":len(h)-1,
                   "relative_residual":float(np.linalg.norm(a@x-b)/np.linalg.norm(b))})
    out.mkdir(parents=True,exist_ok=True)
    (out/"benchmark.json").write_text(json.dumps(data,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.3),layout="constrained")
    c=data["convergence"]
    hs=np.array([r["h"] for r in c]); errors=np.array([r["relative_l2_error"] for r in c])
    axes[0].loglog(hs,errors,"o-",label="Native PCG")
    axes[0].loglog(hs,errors[-1]*(hs/hs[-1])**2,"--",label="Second order")
    axes[0].set(xlabel="Grid spacing",ylabel="Relative L2 error",title="Manufactured solution")
    axes[0].legend()
    for backend,nt in [("SciPy CSR",1)]+[("C++ OpenMP matrix-free",x) for x in threads]:
        p=[r for r in data["profiling"] if r["backend"]==backend and r["threads"]==nt]
        axes[1].loglog([r["n"]**2 for r in p],[r["seconds"] for r in p],"o-",label=f"{'Native' if 'C++' in backend else 'CSR'}, {nt} thread(s)")
    axes[1].set(xlabel="Interior unknowns",ylabel="Median seconds",title="Time to common residual")
    axes[1].legend(fontsize=8)
    for jacobi in (False,True):
        p=[r for r in data["preconditioning"] if r["jacobi"]==jacobi]
        axes[2].semilogx([r["contrast"] for r in p],[r["iterations"] for r in p],"o-",label="Jacobi PCG" if jacobi else "CG")
    axes[2].set(xlabel="Conductivity contrast",ylabel="Iterations",title="Heterogeneous diffusion")
    axes[2].legend()
    fig.savefig(out/"benchmark.png",dpi=160)
    print(json.dumps({"output":str(out),"native_cases":len(sizes)*len(threads),"status":"all residual gates passed"},indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--sizes",type=int,nargs="+",default=[32,64,128,256])
    p.add_argument("--threads",type=int,nargs="+",default=[1,2,4])
    p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    if min(a.sizes)<2 or min(a.threads)<1 or a.repeats<1: p.error("invalid benchmark controls")
    run(a.output,a.sizes,a.threads,a.repeats)
if __name__=="__main__":main()
