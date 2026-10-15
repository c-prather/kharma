import h5py, numpy as np, glob

files = sorted(glob.glob("cylmodes.out0.00*.phdf"))
for f in files[-8:]:
    h = h5py.File(f)
    t = h["Info"].attrs["Time"]
    if "divB" in h:
        divB = h["divB"][0, 0]
        ij = np.unravel_index(np.abs(divB).argmax(), divB.shape)
        # profile of max divB per i (row) to see if localized to band rows
        per_i = np.abs(divB).max(axis=0)
        bad_i = np.argsort(per_i)[-4:]
        print("t=%6.2f maxdivB=%.3e at(j,i)=%s worst_i=%s" %
              (t, np.abs(divB).max(), ij, sorted(bad_i.tolist())))
    else:
        print(f, "keys:", [k for k in h.keys() if "B" in k][:10])
