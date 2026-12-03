"""Single-process CKKS weighted aggregation feasibility, not secure deployment."""
import json,time
import numpy as np

def experiment():
    import tenseal as ts
    rng=np.random.default_rng(42); values=rng.normal(size=(5,513)); counts=np.array([50,60,70,80,90]); weights=counts/counts.sum()
    secret=ts.context(ts.SCHEME_TYPE.CKKS,poly_modulus_degree=8192,coeff_mod_bit_sizes=[60,40,40,60]); secret.global_scale=2**40
    public=ts.context_from(secret.serialize(save_secret_key=False)); start=time.perf_counter()
    encrypted=[ts.ckks_vector(public,v.tolist()) for v in values]; payloads=[v.serialize() for v in encrypted]
    server=[ts.ckks_vector_from(public,p) for p in payloads]; total=server[0]*float(weights[0])
    for v,w in zip(server[1:],weights[1:]): total+=v*float(w)
    output=total.serialize(); decoded=np.array(ts.ckks_vector_from(secret,output).decrypt()); expected=weights@values
    result=dict(max_absolute_error=float(np.max(np.abs(decoded-expected))),seconds=time.perf_counter()-start,ciphertext_upload_bytes=sum(map(len,payloads)),plaintext_upload_bytes=values.nbytes,aggregate_bytes=len(output)); assert result['max_absolute_error']<1e-3; return result
if __name__=='__main__': print(json.dumps(experiment(),indent=2))
