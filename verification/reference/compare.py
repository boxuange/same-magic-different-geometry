"""Cross-check independent dense and finite-entropy output against exact data."""
from exact import HERE, ORIG, Q, sp, json, np
from design import read, mat


def scalar(g,k,C,G):
    axes = {"Z":sp.Matrix([0,0,1]),"n":sp.Matrix([1,2,2])/3,"m":sp.Matrix([2,1,-2])/3}
    source,label = k.split("/")
    i = source[1]
    a = axes[source[0]]
    if len(source)==4:
        j,b = source[3],axes[source[2]]
        u,_,part = label.partition(".")
        if part=="ii":
            j,b = i,a
        elif part=="jj":
            i,a = j,b
        return (a.T*C[u,i,j]*b)[0]
    if label in ("nested","check34","check45"):
        return sp.Integer(0)
    if label=="corner":
        D = -G["0:12"]
    elif label in ("defect","aux_corner"):
        D = -G["4:35"]
    elif "|" in label:
        D = -G["4:"+label.split("|")[1].replace("4","")]
    else:
        D = C[label,i,i]
    return (a.T*D*a)[0]


def check(g,z,d,f,cert):
    E,R,G,C = read(g)
    dense,spec,fd = {},{},{}
    count = 0
    for u,r in R.items():
        X = z[g+"_C"+u]
        A = np.array(mat(r["C"]),float)
        assert X.shape==A.shape
        count += len(X)*(len(X)+1)//2
        dense[u] = float(np.max(np.abs(X-A)))
    assert f["status"]=="PASS"
    for k,v in f[g]["results"].items():
        val = float(scalar(g,k,C,G))
        spec[k] = abs(val-v["richardson_fine"][0])
        fd[k] = abs(val-v["richardson_fine"][3])
    models = [("extended","pairs_and_mixed","whole_with_mixed"),
              ("regular","all_joint","safe_with_pairs")]
    if g=="bridge":
        models += [("original","triangles","original"),("original","edges","pure_edges")]
    else:
        models += [("original","edges","original"),("plus03","edges","plus03"),
                   ("plus03","joint4","plus03_repaired")]
    for label,kind,report in models:
        x,y = d[g]["fits"][label][kind],cert[g]["designs"][report]
        assert x["rank"]==y["rank"] and x["shape"][0]==y["observations"]
        assert abs(x["eta_Z"]-float(Q(y["eta_Z_squared"]))**.5)<1.e-12
    maxima = [max(v.values()) for v in (dense,spec,fd)]
    assert maxima[0]<1e-12 and max(maxima)<1e-9
    print(g,count,len(spec),maxima)
    return dict(upper_triangle_entries=count,dense_max=maxima[0],spectral_max=maxima[1],
                finite_difference_max=maxima[2],dense_errors=dense,spectral_errors=spec,FD_errors=fd)


if __name__=="__main__":
    d,f,cert = [json.loads((HERE/path).read_text(encoding="utf8"))
                for path in ("numerical/dense_ee.json","entropy/check.json","design.json")]
    with np.load(HERE/"numerical/dense_ee.npz",allow_pickle=False) as z:
        data = {g:check(g,z,d,f,cert) for g in ORIG}
    (HERE/"comparison.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("PASS")
