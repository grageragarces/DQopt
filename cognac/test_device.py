import os
# kill any leftover Cloud-instance env var
os.environ.pop("QISKIT_IBM_RUNTIME_INSTANCE", None)
os.environ.pop("QISKIT_IBM_INSTANCE", None)

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Batch
from qiskit import QuantumCircuit

# explicit: Open plan channel
svc = QiskitRuntimeService(channel="ibm_quantum_platform")
print("svc.channel:", getattr(svc, "channel", None))
print("svc.instance:", getattr(svc, "instance", None))
print("backends:", [b.name for b in svc.backends(simulator=False)])

backend = svc.backend("ibm_torino")  # or "ibm_brisbane"
qc = QuantumCircuit(1); qc.h(0)

# explicit: instance=None to avoid CRN fallback
with Batch(backend=backend, instance=None) as batch:
    job = SamplerV2(mode=batch).run([qc], shots=100)

print("status:", job.status())
print("result:", job.result().quasi_dists[0])
